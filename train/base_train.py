"""双卡 DeepSpeed ZeRO-2 训练共享底层积木（领域无关）。

职责：
    仅封装所有数据集训练时完全一致、且最容易踩坑的底层函数，让各数据集脚本
    （如 `train/slake_train.py`）只需几十行就能从上到下看清完整训练主流程：
    1. `load_model_and_adapter`：加载冻结 Qwen3-VL-8B 底座并挂载 Q-DS-MSConv Adapter；
    2. `build_train_val_loaders`：构造分布式训练（右填充防泄漏）与验证（左填充）DataLoader；
    3. `train_one_epoch`：单 Epoch 微步前向/反向/梯度聚合与 CSV 记录；
    4. `distributed_validate`：多卡并行生成 + 跨卡按样本 id 去重 + 动态指标汇总。
输入：
    由各数据集训练脚本（如 `train/slake_train.py`）按需调用。
输出：
    无独立命令行入口，仅提供高复用底层函数。
"""

import time
from typing import Optional

import torch
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from config.base_config import BaseConfig
from data import QwenVLCollator
from model import LoraInjector, QDSMSConvInjector
from utils import (
    ExperimentLogger,
    all_gather_objects,
    all_reduce_mean,
    compute_vqa_metrics,
)


def resolve_dtype(dtype_name: str) -> torch.dtype:
    """将配置中的精度字符串转为 torch.dtype。"""
    mapping = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    assert dtype_name in mapping, f"不支持的精度配置: {dtype_name}"
    return mapping[dtype_name]


def load_model_and_adapter(
    cfg: BaseConfig,
    local_rank: int,
):
    """在指定本地卡加载冻结 Qwen3-VL-8B 底座，并按 cfg.adapter_type 挂载 Q-DS-MSConv 或 LoRA。"""
    processor = AutoProcessor.from_pretrained(
        cfg.model_path, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.model_path,
        dtype=resolve_dtype(cfg.dtype),
        device_map={"": local_rank},
    )
    if cfg.adapter_type == "q_ds_msconv":
        injector = QDSMSConvInjector.from_config(model, processor.tokenizer, cfg)
    elif cfg.adapter_type == "lora":
        injector = LoraInjector.from_config(model, processor.tokenizer, cfg)
    else:
        raise AssertionError(f"不支持的 adapter_type: {cfg.adapter_type}")
    return processor, model, injector


def build_train_val_loaders(
    cfg: BaseConfig,
    processor: AutoProcessor,
    train_ds,
    val_ds=None,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[DataLoader, Optional[DataLoader], Optional[DistributedSampler]]:
    """构造分布式训练/验证 DataLoader（训练右填充防标签泄漏；无验证集时 val_ds=None 返回 None）。"""
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed)
        if world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.per_device_train_batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=cfg.num_workers,
        collate_fn=QwenVLCollator(processor, cfg.system_prompt, mode="train"),
        drop_last=False,
    )

    if val_ds is None:
        return train_loader, None, train_sampler

    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
        if world_size > 1
        else None
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.per_device_eval_batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=QwenVLCollator(processor, cfg.system_prompt, mode="eval"),
    )
    return train_loader, val_loader, train_sampler


def train_one_epoch(
    engine,
    injector: QDSMSConvInjector,
    train_loader: DataLoader,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    log_every_steps: int,
    global_micro_step: int,
    logger: ExperimentLogger,
) -> tuple[float, int]:
    """执行单个 Epoch 的 DeepSpeed 微步训练循环，返回 (本轮平均 loss, 更新后的全局微步数)。"""
    injector.set_train_mode()
    epoch_loss_sum = 0.0
    epoch_steps = 0
    t0 = time.time()

    for step_idx, batch in enumerate(train_loader, start=1):
        batch_gpu = {k: v.to(device) for k, v in batch.items()}
        # 绑定当前 batch 的问题片段嵌入，让 visual 出口钩子拿到对应问题引导向量
        with injector.bind_question(batch_gpu["input_ids"]):
            loss = engine(**batch_gpu).loss

        engine.backward(loss)
        engine.step()

        loss_val = all_reduce_mean(loss.item(), device=device)
        epoch_loss_sum += loss_val
        epoch_steps += 1
        global_micro_step += 1

        if step_idx % log_every_steps == 0 or step_idx == len(train_loader):
            cur_lr = float(engine.get_lr()[0])
            logger.log(
                f"Epoch {epoch}/{total_epochs} | Step {step_idx}/{len(train_loader)} | "
                f"loss={loss_val:.4f} | lr={cur_lr:.2e}"
            )
            logger.log_csv(
                {
                    "epoch": epoch,
                    "step_in_epoch": step_idx,
                    "global_micro_step": global_micro_step,
                    "loss": round(loss_val, 6),
                    "lr": cur_lr,
                },
                filename="train_log.csv",
            )

    avg_loss = epoch_loss_sum / max(1, epoch_steps)
    logger.log(f"Epoch {epoch} 训练结束 | avg_loss={avg_loss:.4f} | time={time.time() - t0:.1f}s")
    return avg_loss, global_micro_step


@torch.no_grad()
def distributed_validate(
    model: Qwen3VLForConditionalGeneration,
    processor: AutoProcessor,
    injector: QDSMSConvInjector,
    val_loader: DataLoader,
    device: torch.device,
    max_new_tokens: int,
    logger: Optional[ExperimentLogger] = None,
    log_every_batches: int = 50,
) -> dict:
    """在验证集上多卡并行贪心生成，跨卡汇总后按样本 id 去重（消除奇数集尾部补齐重复）。"""
    injector.set_eval_mode()
    # 清空采样参数，避免 transformers 4.57 在 do_sample=False 时反复打警告
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    local_records: list[tuple[str, str, str, str]] = []
    total_batches = len(val_loader)
    for batch_idx, batch in enumerate(val_loader, start=1):
        model_inputs = {k: v.to(device) for k, v in batch["model_inputs"].items()}
        prompt_len = model_inputs["input_ids"].shape[1]

        with injector.bind_question(model_inputs["input_ids"]):
            gen_ids = model.generate(
                **model_inputs, max_new_tokens=max_new_tokens, do_sample=False
            )

        decoded = processor.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)
        for sid, pred, ref, cat in zip(
            batch["ids"], decoded, batch["answers"], batch["categories"]
        ):
            local_records.append((sid, pred.strip(), ref, cat))

        if logger is not None and (
            batch_idx % log_every_batches == 0 or batch_idx == total_batches
        ):
            logger.log(f"验证进度 (Rank0): Batch {batch_idx}/{total_batches}")

    gathered_lists = all_gather_objects(local_records)
    # 按样本 id 严格去重，保证 DistributedSampler(drop_last=False) 补齐的样本不重复计分
    seen_ids: set[str] = set()
    preds, refs, cats = [], [], []
    for shard in gathered_lists:
        for sid, pred, ref, cat in shard:
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            preds.append(pred)
            refs.append(ref)
            cats.append(cat)

    return compute_vqa_metrics(preds, refs, cats)
