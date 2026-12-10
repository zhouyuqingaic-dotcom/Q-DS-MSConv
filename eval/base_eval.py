"""单卡脱离 NCCL 评测共享底层积木（领域无关）。

职责：
    仅封装评测阶段的共享底层函数，让各数据集脚本（如 `eval/slake_eval.py`）直接呈现
    从数据加载、单卡生成、规则计分到 DeepSeek 语义复核的完整透明流程：
    1. `load_eval_model`：单卡加载冻结 Qwen3-VL-8B 底座与可选 Adapter 增量权重（自动识别 Q-SF）；
    2. `generate_predictions`：在单卡 DataLoader 上批量贪心解码并统计规则指标；
    3. `infer_pred_meta`：从已保存的 `eval_<split>_predictions.json` 路径推断文件前缀与实验元信息。
输入：
    由各数据集评测脚本（如 `eval/slake_eval.py`）按需调用。
输出：
    无独立命令行入口，仅提供高复用底层函数。
"""

import os
from pathlib import Path
import re
from typing import Any, Optional

from config.base_config import BaseConfig
from utils import ExperimentLogger, compute_vqa_metrics


def infer_pred_meta(pred_file: str) -> tuple[str, str, str, int]:
    """从预测文件路径自动推断 (输出前缀, split, exp_name, seed)，供 --judge_only 复用命名规范。"""
    pred_path = Path(pred_file).resolve()
    fname = pred_path.name
    prefix = fname[: -len("_predictions.json")] if fname.endswith("_predictions.json") else pred_path.stem
    split = prefix[len("eval_") :] if prefix.startswith("eval_") else prefix

    match = re.match(r"^(.*)_seed(\d+)$", pred_path.parent.name)
    if match:
        exp_name, seed = match.group(1), int(match.group(2))
    else:
        exp_name, seed = pred_path.parent.name or "exp", 0
    return prefix, split, exp_name, seed


def load_eval_model(
    cfg: BaseConfig,
    ckpt_path: Optional[str] = None,
    device_index: int = 0,
) -> tuple[Any, Any, Optional[Any], Optional[dict]]:
    """单卡加载 Qwen3-VL-8B 底座，若传入 ckpt_path 则自动读取结构配置并挂载 Adapter。"""
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from model import LoraInjector, QDSMSConvInjector

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    assert cfg.dtype in dtype_map, f"不支持的精度配置: {cfg.dtype}"

    if ckpt_path is not None:
        assert os.path.isfile(ckpt_path), f"指定的 Adapter 权重不存在: {ckpt_path}"
        # 从权重元数据自动同步 adapter_type 与结构超参，兼容 Q-DS-MSConv（含 Q-SF）与 LoRA 权重
        ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)["arch_config"]
        cfg.adapter_type = str(ckpt_meta.get("adapter_type", "q_ds_msconv"))
        if cfg.adapter_type == "lora":
            cfg.lora_r = int(ckpt_meta["lora_r"])
            cfg.lora_alpha = int(ckpt_meta["lora_alpha"])
            cfg.lora_dropout = float(ckpt_meta.get("lora_dropout", cfg.lora_dropout))
            cfg.lora_target_modules = tuple(ckpt_meta["lora_target_modules"])
        else:
            cfg.use_spatial_gate = bool(ckpt_meta["use_spatial_gate"])

    processor = AutoProcessor.from_pretrained(
        cfg.model_path, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.model_path, dtype=dtype_map[cfg.dtype], device_map={"": device_index}
    )

    injector = None
    arch_info = None
    if ckpt_path is not None:
        if cfg.adapter_type == "lora":
            injector = LoraInjector.from_config(model, processor.tokenizer, cfg)
        elif cfg.adapter_type == "q_ds_msconv":
            injector = QDSMSConvInjector.from_config(model, processor.tokenizer, cfg)
        else:
            raise AssertionError(f"不支持的权重 adapter_type: {cfg.adapter_type}")
        arch_info = injector.load_adapter(ckpt_path)

    return processor, model, injector, arch_info


def generate_predictions(
    model,
    processor,
    dataloader,
    device,
    max_new_tokens: int,
    injector=None,
    logger: Optional[ExperimentLogger] = None,
    log_every_batches: int = 20,
) -> tuple[dict, list[dict]]:
    """在单卡 DataLoader 上批量贪心解码，返回 (规则指标字典, 逐条预测记录列表)。"""
    import torch

    model.eval()
    if injector is not None:
        injector.set_eval_mode()

    # 清空采样参数，避免贪心生成（do_sample=False）时刷出无效告警
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    predictions: list[str] = []
    references: list[str] = []
    categories: list[str] = []
    records: list[dict] = []
    total_batches = len(dataloader)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader, start=1):
            model_inputs = {k: v.to(device) for k, v in batch["model_inputs"].items()}
            prompt_len = model_inputs["input_ids"].shape[1]

            if injector is not None:
                with injector.bind_question(model_inputs["input_ids"]):
                    gen_ids = model.generate(
                        **model_inputs, max_new_tokens=max_new_tokens, do_sample=False
                    )
            else:
                gen_ids = model.generate(
                    **model_inputs, max_new_tokens=max_new_tokens, do_sample=False
                )

            # 仅解码新生成的回答段：[B, L_prompt + L_new] -> [B, L_new]
            decoded = processor.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)
            for sid, q, ref, pred, cat, meta in zip(
                batch["ids"],
                batch["questions"],
                batch["answers"],
                decoded,
                batch["categories"],
                batch["metas"],
            ):
                pred_clean = pred.strip()
                predictions.append(pred_clean)
                references.append(ref)
                categories.append(cat)
                records.append(
                    {
                        "id": sid,
                        "category": cat,
                        "question": q,
                        "reference": ref,
                        "prediction": pred_clean,
                        "meta": meta,
                    }
                )

            if logger is not None and (
                batch_idx % log_every_batches == 0 or batch_idx == total_batches
            ):
                logger.log(
                    f"评测进度: Batch {batch_idx}/{total_batches} | 已完成 {len(predictions)} 条样本"
                )

    metrics = compute_vqa_metrics(predictions, references, categories)
    return metrics, records
