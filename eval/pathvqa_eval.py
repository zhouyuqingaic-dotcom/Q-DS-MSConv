"""PathVQA 病理显微影像 VQA 单卡独立评测 + DeepSeek LLM-Judge 一体化脚本。

职责：
    将 PathVQA（`validation` 6,259 条 / `test` 6,719 条）的单卡生成评测与 DeepSeek 病理临床语义复核
    统一收口在一个线性可读的脚本中，支持三种用法：
    1. 纯离线单卡评测（默认）：
       CUDA_VISIBLE_DEVICES=4 python eval/pathvqa_eval.py --split test
    2. 单卡评测 + 顺手跑 DeepSeek OPEN 题病理语义复核：
       CUDA_VISIBLE_DEVICES=4 python eval/pathvqa_eval.py \
         --split test --ckpt outputs/pathvqa/v2p_base_seed42/best_adapter.pt --use_llm_judge
    3. 纯 CPU 对已保存的预测文件补跑/重跑 DeepSeek 复核（完全不占 GPU，支持 --dry_run 与断点续评）：
       python eval/pathvqa_eval.py --judge_only outputs/pathvqa/.../eval_test_predictions.json [--dry_run]
输入：
    命令行参数（见 `parse_args()`）；使用 LLM 复核前需在终端设置 `export DEEPSEEK_API_KEY=...`。
输出：
    在 `output_dir` 下落盘规则指标/预测 JSON，以及（启用裁判时）双轨 `*_judge_metrics.json`、
    `*_judge_predictions.json` 与 `*_judge_cache.jsonl`；同步输出纯净日志至 `logs/pathvqa/`。
"""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import LLMJudgeConfig, get_config
from eval.base_eval import generate_predictions, infer_pred_meta, load_eval_model
from utils import (
    DeepSeekJudgeClient,
    ExperimentLogger,
    build_log_filename,
    format_judge_metrics,
    format_metrics,
    plan_judge_workload,
    run_llm_judge_on_records,
    seed_everything,
    silence_progress_bars,
)


def parse_args() -> argparse.Namespace:
    """解析 PathVQA 评测与 LLM 复核命令行参数（未传入项默认直接读取 config/pathvqa_config.py）。"""
    parser = argparse.ArgumentParser(description="PathVQA 单卡独立评测 + DeepSeek 病理临床语义裁判")
    parser.add_argument("--split", type=str, default="test", help="评测划分：train / val / test")
    parser.add_argument("--ckpt", type=str, default=None, help="Adapter 权重路径（不传则测 Zero-Shot Base）")
    parser.add_argument("--batch_size", type=int, default=None, help="单卡评测 batch size（默认读 PathVQAConfig: 16）")
    parser.add_argument("--max_new_tokens", type=int, default=None, help="最大生成 token 数（默认读 PathVQAConfig: 48）")
    parser.add_argument("--max_samples", type=int, default=None, help="仅评测前 N 条样本（冒烟调试用）")
    parser.add_argument("--exp_name", type=str, default=None, help="覆盖实验名称（Zero-Shot 默认 zero_shot_base）")
    parser.add_argument("--seed", type=int, default=None, help="覆盖随机种子（默认读 PathVQAConfig）")
    parser.add_argument("--output_root", type=str, default=None, help="覆盖产物根目录（默认读 PathVQAConfig）")
    parser.add_argument("--output_dir", type=str, default=None, help="直接指定完整输出目录")
    parser.add_argument("--log_dir", type=str, default=None, help="覆盖日志目录（默认读 PathVQAConfig）")
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="可选结果文件后缀标签（如 epoch2，防止多次测不同 epoch 互相覆盖 eval_<split>_*.json）",
    )

    # === 集成 DeepSeek LLM-Judge 参数 ===
    parser.add_argument(
        "--use_llm_judge",
        action="store_true",
        help="单卡生成完成后直接对规则未命中的 OPEN 题跑 DeepSeek 病理语义复核",
    )
    parser.add_argument(
        "--judge_only",
        type=str,
        default=None,
        help="纯 CPU 补评模式：直接传入已保存的 eval_*_predictions.json 路径，不加载模型也不占 GPU",
    )
    parser.add_argument("--judge_model", type=str, default=None, help="覆盖裁判模型名（默认读 DEEPSEEK_MODEL）")
    parser.add_argument("--judge_max_workers", type=int, default=None, help="并发 API 请求线程数（默认 8）")
    parser.add_argument("--no_cache", action="store_true", help="忽略断点续评缓存，重新请求全部待审样本")
    parser.add_argument("--dry_run", action="store_true", help="与 --judge_only 搭配：仅统计待审条数，零费用不发请求")
    return parser.parse_args()


def _build_judge_config(args: argparse.Namespace) -> LLMJudgeConfig:
    """按命令行覆盖项构造 LLMJudgeConfig（API Key 仅从环境变量读取）。"""
    judge_cfg = LLMJudgeConfig()
    if args.judge_model:
        judge_cfg.model_name = args.judge_model
    if args.judge_max_workers is not None:
        judge_cfg.max_workers = args.judge_max_workers
    return judge_cfg


def _run_judge_step(
    records: list[dict],
    cfg,
    judge_cfg: LLMJudgeConfig,
    output_dir: str,
    prefix: str,
    split: str,
    no_cache: bool,
    dry_run: bool,
    logger: ExperimentLogger,
) -> None:
    """对预测记录执行“规则短路 + DeepSeek OPEN 题病理语义复核”并落盘双轨指标。"""
    workload = plan_judge_workload(records, target_categories=cfg.judge_target_categories)
    target_desc = ",".join(cfg.judge_target_categories) if cfg.judge_target_categories else "ALL"
    logger.log(
        f"LLM-Judge 拆解 [目标类别={target_desc}] | 总样本={workload['total']} | "
        f"规则命中短路={workload['exact_match_short_circuit']} | "
        f"CLOSED 等非目标短路={workload['rule_only_short_circuit']} | 需审池={workload['need_llm_judge']}"
    )
    if dry_run:
        logger.log("当前为 --dry_run 模式，仅完成调用量预估，未发送任何 API 请求。")
        return

    client = DeepSeekJudgeClient(judge_cfg)
    cache_path = None if no_cache else os.path.join(output_dir, f"{prefix}_judge_cache.jsonl")
    logger.log(
        f"开始 DeepSeek 复核 | model={judge_cfg.model_name} | max_workers={judge_cfg.max_workers} | "
        f"cache={'OFF' if no_cache else cache_path}"
    )

    judge_metrics, judged_records = run_llm_judge_on_records(
        records=records,
        judge_system_prompt=cfg.judge_system_prompt,
        target_categories=cfg.judge_target_categories,
        client=client,
        cache_path=cache_path,
        max_workers=judge_cfg.max_workers,
        logger=logger,
    )
    judge_metrics["judge_config"] = judge_cfg.to_safe_dict()
    logger.log(f"PathVQA LLM-Judge 完成 [{split}] -> {format_judge_metrics(judge_metrics)}")
    logger.save_json(judge_metrics, filename=f"{prefix}_judge_metrics.json")
    logger.save_json(judged_records, filename=f"{prefix}_judge_predictions.json")


def run_judge_only_mode(args: argparse.Namespace) -> None:
    """模式 B（纯 CPU）：直接读取已有预测 JSON 执行 DeepSeek 复核，完全不碰 GPU/PyTorch。"""
    pred_path = Path(args.judge_only).resolve()
    assert pred_path.is_file(), f"找不到预测结果文件: {pred_path}"

    cfg = get_config("pathvqa", **({"log_dir": args.log_dir} if args.log_dir else {}))
    prefix, split, inferred_exp, inferred_seed = infer_pred_meta(str(pred_path))
    exp_name = args.exp_name or inferred_exp
    seed = args.seed if args.seed is not None else inferred_seed
    output_dir = str(pred_path.parent)

    with open(pred_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    assert isinstance(records, list) and len(records) > 0, f"预测文件为空或格式非法: {pred_path}"

    log_name = build_log_filename(
        stage="judge", dataset="pathvqa", exp_name=exp_name, seed=seed, split=split, lang=cfg.lang
    )
    logger = ExperimentLogger(
        output_dir=output_dir, enabled=True, log_dir=cfg.get_log_dir(ROOT_DIR), log_name=log_name
    )
    logger.log(f"启动 PathVQA 纯 CPU 补评模式 | pred_file={pred_path}")
    logger.log(f"日志文件: {logger.project_log_file}")

    _run_judge_step(
        records=records,
        cfg=cfg,
        judge_cfg=_build_judge_config(args),
        output_dir=output_dir,
        prefix=prefix,
        split=split,
        no_cache=args.no_cache,
        dry_run=args.dry_run,
        logger=logger,
    )


def main() -> None:
    args = parse_args()

    # 若指定 --judge_only，直接走纯 CPU 补评分支，连 PyTorch/CUDA 都无需初始化
    if args.judge_only is not None:
        run_judge_only_mode(args)
        return

    # === 1. 单卡评测环境与参数初始化 ===
    silence_progress_bars()
    import torch
    from torch.utils.data import DataLoader, Subset
    from data import QwenVLCollator, build_dataset

    assert torch.cuda.is_available(), "单卡评测需要可用 CUDA 设备"
    device = torch.device("cuda:0")

    # 若开启 --use_llm_judge，在加载 8B 模型前先校验 API Key，避免生成完才发现漏设 Key
    judge_cfg = _build_judge_config(args) if args.use_llm_judge else None
    if judge_cfg is not None:
        judge_cfg.validate()

    overrides: dict = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.output_root is not None:
        overrides["output_root"] = args.output_root
    if args.log_dir is not None:
        overrides["log_dir"] = args.log_dir
    if args.batch_size is not None:
        overrides["per_device_eval_batch_size"] = args.batch_size
    if args.max_new_tokens is not None:
        overrides["max_new_tokens"] = args.max_new_tokens
    if args.exp_name is not None:
        overrides["exp_name"] = args.exp_name
    elif args.ckpt is None:
        overrides["exp_name"] = "zero_shot_base"

    cfg = get_config("pathvqa", **overrides)
    seed_everything(cfg.seed)

    prefix = f"eval_{args.split}_{args.tag}" if args.tag else f"eval_{args.split}"
    split_label = f"{args.split}_{args.tag}" if args.tag else args.split
    output_dir = args.output_dir or cfg.get_output_dir()
    log_name = build_log_filename(
        stage="eval", dataset="pathvqa", exp_name=cfg.exp_name, seed=cfg.seed, split=split_label, lang=cfg.lang
    )
    logger = ExperimentLogger(
        output_dir=output_dir, enabled=True, log_dir=cfg.get_log_dir(ROOT_DIR), log_name=log_name
    )
    logger.save_config(cfg, filename=f"{prefix}_config.json")

    visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    gpu_name = torch.cuda.get_device_name(device)
    mode_tag = f"Adapter({args.ckpt})" if args.ckpt else "Zero-Shot Base"
    logger.log(
        f"启动 PathVQA 单卡评测 | split={args.split} | exp={cfg.exp_name} | seed={cfg.seed} | "
        f"CUDA_VISIBLE_DEVICES={visible_gpus} ({gpu_name}) | mode={mode_tag}"
    )
    logger.log(f"日志文件: {logger.project_log_file}")

    # === 2. 加载模型（可选挂载 Adapter）与 PathVQA 数据集 ===
    processor, model, injector, arch_info = load_eval_model(cfg, ckpt_path=args.ckpt, device_index=0)
    if arch_info is not None:
        logger.log(
            f"已加载 Adapter 权重 | params={arch_info['trainable_params']:,} | "
            f"use_spatial_gate={arch_info['use_spatial_gate']}"
        )

    dataset = build_dataset(cfg, split=args.split)
    if args.max_samples is not None:
        assert args.max_samples > 0, "max_samples 必须大于 0"
        dataset = Subset(dataset, list(range(min(args.max_samples, len(dataset)))))

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.per_device_eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=QwenVLCollator(processor, cfg.system_prompt, mode="eval"),
    )

    # === 3. 批量生成并保存规则指标与逐条预测 ===
    metrics, records = generate_predictions(
        model=model,
        processor=processor,
        dataloader=dataloader,
        device=device,
        max_new_tokens=cfg.max_new_tokens,
        injector=injector,
        logger=logger,
        log_every_batches=50,
    )
    logger.log(f"PathVQA 规则评测完成 [{args.split}] -> {format_metrics(metrics)}")
    logger.save_json(metrics, filename=f"{prefix}_metrics.json")
    logger.save_json(records, filename=f"{prefix}_predictions.json")

    # === 4. 可选：直接串联 DeepSeek OPEN 题病理语义复核 ===
    if judge_cfg is not None:
        _run_judge_step(
            records=records,
            cfg=cfg,
            judge_cfg=judge_cfg,
            output_dir=output_dir,
            prefix=prefix,
            split=args.split,
            no_cache=args.no_cache,
            dry_run=False,
            logger=logger,
        )


if __name__ == "__main__":
    main()
