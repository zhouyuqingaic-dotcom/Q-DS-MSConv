"""PathVQA 病理显微影像 VQA 双卡 DeepSpeed ZeRO-2 训练主脚本（每轮全量验证选优）。

职责：
    面向 PathVQA 官方训练集（19,654 条）与全量验证集（6,259 条）的线性可读双卡训练脚本：
    1. 初始化分布式并硬校验无 NVLink A40 通信红线（NCCL_P2P_DISABLE=1 & NCCL_IB_DISABLE=1）；
    2. 加载 `config/pathvqa_config.py` 配置与纯净日志器（`logs/pathvqa/train_pathvqa_...log`）；
    3. 冻结 Qwen3-VL-8B 底座并挂载 Q-DS-MSConv Adapter（9.88M / 10.14M）；
    4. 每轮训练后在全量 6,259 条验证集上多卡并行生成 + 精确去重选优，保存 `epoch{e}_adapter.pt`、
       `last_adapter.pt` 与最优 `best_adapter.pt`（仅存约 19MB 增量权重）。
输入：
    双卡启动示例：
    CUDA_VISIBLE_DEVICES=4,5 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
      torchrun --nproc_per_node=2 train/pathvqa_train.py
输出：
    产物落盘于 `outputs/pathvqa/<exp_name>_seed<seed>/`，日志落盘于 `logs/pathvqa/`。
"""

import argparse
import math
import os
from pathlib import Path
import sys

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# 关闭 tokenizer 多线程竞争告警，避免 DataLoader 子进程日志杂乱
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch.utils.data import Subset

from config import build_ds_config, get_config
from data import build_dataset
from train.base_train import (
    build_train_val_loaders,
    distributed_validate,
    load_model_and_adapter,
    train_one_epoch,
)
from utils import (
    ExperimentLogger,
    barrier,
    build_log_filename,
    format_metrics,
    init_distributed,
    is_main_process,
    seed_everything,
    silence_progress_bars,
)


def parse_args() -> argparse.Namespace:
    """解析 PathVQA 训练命令行参数（未传入项默认直接读取 config/pathvqa_config.py）。"""
    parser = argparse.ArgumentParser(description="PathVQA 双卡 DeepSpeed ZeRO-2 训练脚本（每轮全量验证）")
    parser.add_argument("--local_rank", type=int, default=0, help="分布式框架注入的本地卡号")
    parser.add_argument("--exp_name", type=str, default=None, help="覆盖实验名称（默认读 PathVQAConfig）")
    parser.add_argument("--seed", type=int, default=None, help="覆盖随机种子（默认读 PathVQAConfig）")
    parser.add_argument("--output_root", type=str, default=None, help="覆盖产物根目录（默认读 PathVQAConfig）")
    parser.add_argument("--log_dir", type=str, default=None, help="覆盖日志目录（默认读 PathVQAConfig）")
    parser.add_argument(
        "--adapter_type",
        type=str,
        choices=["q_ds_msconv", "lora"],
        default=None,
        help="挂载微调结构：q_ds_msconv（默认）或 lora（同参数量基线）",
    )
    parser.add_argument("--lora_r", type=int, default=None, help="LoRA 秩（仅 adapter_type=lora 生效，默认 10）")
    parser.add_argument("--lora_alpha", type=int, default=None, help="LoRA 缩放系数（仅 adapter_type=lora 生效，默认 20）")
    parser.add_argument("--use_spatial_gate", action="store_true", help="是否开启可选 Q-SF 空间门控")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数（默认读 PathVQAConfig: 3）")
    parser.add_argument("--batch_size", type=int, default=None, help="单卡微批大小（默认读 PathVQAConfig: 4）")
    parser.add_argument("--eval_batch_size", type=int, default=None, help="验证单卡批大小（默认读 PathVQAConfig: 16）")
    parser.add_argument("--grad_accum", type=int, default=None, help="梯度累积步数（默认读 PathVQAConfig: 4）")
    parser.add_argument("--lr", type=float, default=None, help="峰值学习率（默认读 PathVQAConfig: 2e-4）")
    parser.add_argument("--max_train_samples", type=int, default=None, help="仅用前 N 条训练（冒烟用）")
    parser.add_argument("--max_val_samples", type=int, default=None, help="仅用前 N 条验证（默认全量 6,259 条）")
    parser.add_argument("--skip_val", action="store_true", help="跳过每轮验证（极端调试用）")
    parser.add_argument(
        "--no_save_every_epoch",
        action="store_true",
        help="关闭每轮保存 epoch{e}_adapter.pt（仍保留 best_adapter.pt 与 last_adapter.pt）",
    )
    return parser.parse_args()


def main() -> None:
    silence_progress_bars()
    args = parse_args()

    # === 1. 初始化双卡分布式，并强制校验无 NVLink A40 通信红线 ===
    rank, local_rank, world_size, device = init_distributed(require_nccl_env=True)

    # === 2. 构建 PathVQA 配置（优先尊重 config/pathvqa_config.py，命令行显式传入时覆盖） ===
    overrides: dict = {}
    if args.exp_name is not None:
        overrides["exp_name"] = args.exp_name
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.output_root is not None:
        overrides["output_root"] = args.output_root
    if args.log_dir is not None:
        overrides["log_dir"] = args.log_dir
    if args.adapter_type is not None:
        overrides["adapter_type"] = args.adapter_type
    if args.lora_r is not None:
        overrides["lora_r"] = args.lora_r
    if args.lora_alpha is not None:
        overrides["lora_alpha"] = args.lora_alpha
    if args.use_spatial_gate:
        overrides["use_spatial_gate"] = True
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["per_device_train_batch_size"] = args.batch_size
    if args.eval_batch_size is not None:
        overrides["per_device_eval_batch_size"] = args.eval_batch_size
    if args.grad_accum is not None:
        overrides["gradient_accumulation_steps"] = args.grad_accum
    if args.lr is not None:
        overrides["learning_rate"] = args.lr

    cfg = get_config("pathvqa", **overrides)
    seed_everything(cfg.seed + rank)

    output_dir = cfg.get_output_dir()
    log_name = build_log_filename(
        stage="train", dataset="pathvqa", exp_name=cfg.exp_name, seed=cfg.seed, lang=cfg.lang
    )
    logger = ExperimentLogger(
        output_dir=output_dir,
        enabled=is_main_process(),
        log_dir=cfg.get_log_dir(ROOT_DIR),
        log_name=log_name,
    )
    logger.save_config(cfg)

    visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    logger.log(
        f"启动 PathVQA 训练（每轮全量验证） | exp={cfg.exp_name} | seed={cfg.seed} | "
        f"world_size={world_size} | CUDA_VISIBLE_DEVICES={visible_gpus} ({gpu_name}) | "
        f"adapter={cfg.adapter_type} | Q-SF={cfg.use_spatial_gate}"
    )
    logger.log(f"日志文件: {logger.project_log_file}")

    # === 3. 加载冻结底座与 Adapter（Q-DS-MSConv 或 LoRA） ===
    processor, model, injector = load_model_and_adapter(cfg, local_rank=local_rank)
    logger.log(f"Adapter ({cfg.adapter_type}) 已挂载，可训练参数量: {injector.count_trainable_params():,}")

    # === 4. 构建 PathVQA 训练/验证集与 DeepSpeed ZeRO-2 引擎 ===
    train_ds = build_dataset(cfg, split="train")
    val_ds = build_dataset(cfg, split="val")  # PathVQAConfig 自动映射至 validation-*.parquet
    if args.max_train_samples is not None:
        train_ds = Subset(train_ds, list(range(min(args.max_train_samples, len(train_ds)))))
    if args.max_val_samples is not None:
        val_ds = Subset(val_ds, list(range(min(args.max_val_samples, len(val_ds)))))

    train_loader, val_loader, train_sampler = build_train_val_loaders(
        cfg, processor, train_ds, val_ds, rank=rank, world_size=world_size
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg.gradient_accumulation_steps))
    total_training_steps = steps_per_epoch * cfg.epochs
    ds_cfg = build_ds_config(cfg, total_training_steps=total_training_steps, world_size=world_size)
    logger.save_json(ds_cfg, filename="ds_config.json")
    logger.log(
        f"PathVQA 数据规模: train={len(train_ds)}, val={len(val_ds)} | "
        f"micro_bs={cfg.per_device_train_batch_size}, eval_bs={cfg.per_device_eval_batch_size}, "
        f"grad_accum={cfg.gradient_accumulation_steps}, epochs={cfg.epochs}, total_opt_steps={total_training_steps}"
    )

    # 在函数内延迟导入 deepspeed，避免 DataLoader 子进程重复触发 DeepSpeed 初始化打印
    import deepspeed

    engine, _, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=injector.trainable_parameters(),
        config=ds_cfg,
    )

    # === 5. 逐轮训练、全量验证选优与增量权重落盘 ===
    best_oa = -1.0
    global_micro_step = 0
    best_ckpt_path = os.path.join(output_dir, "best_adapter.pt")
    last_ckpt_path = os.path.join(output_dir, "last_adapter.pt")

    for epoch in range(1, cfg.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        avg_train_loss, global_micro_step = train_one_epoch(
            engine=engine,
            injector=injector,
            train_loader=train_loader,
            device=device,
            epoch=epoch,
            total_epochs=cfg.epochs,
            log_every_steps=cfg.log_every_steps,
            global_micro_step=global_micro_step,
            logger=logger,
        )

        barrier()
        if is_main_process():
            injector.save_adapter(last_ckpt_path)
            if not args.no_save_every_epoch:
                ep_ckpt_path = os.path.join(output_dir, f"epoch{epoch}_adapter.pt")
                injector.save_adapter(ep_ckpt_path)

        if not args.skip_val:
            val_metrics = distributed_validate(
                model=engine.module,
                processor=processor,
                injector=injector,
                val_loader=val_loader,
                device=device,
                max_new_tokens=cfg.max_new_tokens,
                logger=logger,
                log_every_batches=50,
            )
            val_oa = val_metrics["OA"]
            logger.log(f"Epoch {epoch} Val -> {format_metrics(val_metrics)}")

            val_row = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 6),
                "OA": round(val_metrics["OA"], 6),
                "AA": round(val_metrics["AA"], 6),
                "Token_F1": round(val_metrics["Token_F1"], 6),
            }
            for cat, stats in val_metrics["per_category"].items():
                val_row[f"{cat}_Acc"] = round(stats["acc"], 6)
            logger.log_csv(val_row, filename="val_log.csv")

            if val_oa > best_oa:
                best_oa = val_oa
                if is_main_process():
                    injector.save_adapter(best_ckpt_path)
                    logger.save_json(val_metrics, filename="best_val_metrics.json")
                    logger.log(f"刷新最优 Val OA={best_oa * 100:.2f}%，已保存至 {best_ckpt_path}")

        barrier()

    logger.log(f"PathVQA 训练完成！最优 Val OA={best_oa * 100:.2f}% | 输出目录: {output_dir}")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
