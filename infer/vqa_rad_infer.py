"""VQA-RAD 医学放射影像 VQA 单卡官方测试集评测与同屏对比一体化脚本。

职责：
    因 VQA-RAD 无官方验证集，本脚本统一承担 `test_official.jsonl`（451 条：CLOSED 272 / OPEN 179）
    上的全部推理与评测任务，支持四种模式：
    1. 官方测试集 Zero-Shot Base 批量量化评测 + DeepSeek OPEN 题复核（默认模式，不传 --ckpt）：
       CUDA_VISIBLE_DEVICES=4 python infer/vqa_rad_infer.py --use_llm_judge
    2. 官方测试集 Adapter 增量权重批量量化评测 + DeepSeek 复核（支持 --tag 对比不同 epoch）：
       CUDA_VISIBLE_DEVICES=4 python infer/vqa_rad_infer.py \
         --ckpt outputs/vqa_rad/v2p_base_seed42/last_adapter.pt --use_llm_judge
    3. 纯 CPU 补跑/重跑 DeepSeek 临床语义复核（不占 GPU，支持 --dry_run 与断点续评）：
       python infer/vqa_rad_infer.py --judge_only outputs/vqa_rad/.../test_predictions.json [--dry_run]
    4. Base vs Adapter 同屏抽样对比模式（传入 --compare 或 --image，默认读取 last_adapter.pt）：
       CUDA_VISIBLE_DEVICES=4 python infer/vqa_rad_infer.py --compare --num_samples 5 --use_llm_judge
输入：
    命令行参数（见 `parse_args()`）；使用 LLM 复核前需在终端设置 `export DEEPSEEK_API_KEY=...`。
输出：
    批量模式在 `output_dir` 下落盘 `test*_metrics.json`、`test*_predictions.json` 及双轨
    `test*_judge_metrics.json` / `test*_judge_predictions.json`；同屏模式打印逐条对比结果；
    全模式同步输出纯净日志至 `logs/vqa_rad/`。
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
from infer.base_infer import compare_one_sample, judge_single_prediction, load_infer_model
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
    """解析 VQA-RAD 官方测试集评测、纯 CPU 复核与同屏对比命令行参数。"""
    parser = argparse.ArgumentParser(
        description="VQA-RAD 单卡官方测试集量化评测 + DeepSeek 裁判 + Base vs Ours 同屏对比"
    )
    # === 通用与路径参数（未传入项默认直接读取 config/vqa_rad_config.py） ===
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Adapter 权重路径（批量模式不传则测 Zero-Shot Base；--compare 模式不传则自动读 last_adapter.pt）",
    )
    parser.add_argument("--exp_name", type=str, default=None, help="覆盖实验名称（Zero-Shot 默认 zero_shot_base）")
    parser.add_argument("--seed", type=int, default=None, help="覆盖随机种子（默认读 VqaRadConfig）")
    parser.add_argument("--output_root", type=str, default=None, help="覆盖产物根目录（默认读 VqaRadConfig）")
    parser.add_argument("--output_dir", type=str, default=None, help="直接指定完整输出目录")
    parser.add_argument("--log_dir", type=str, default=None, help="覆盖日志目录（默认读 VqaRadConfig）")
    parser.add_argument("--max_new_tokens", type=int, default=None, help="最大生成 token 数（默认读 VqaRadConfig: 48）")

    # === 批量官方测试集量化评测参数 ===
    parser.add_argument("--batch_size", type=int, default=None, help="单卡批量推理 batch size（默认读 VqaRadConfig: 8）")
    parser.add_argument("--max_samples", type=int, default=None, help="仅评测前 N 条样本（冒烟调试用）")
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="可选结果文件后缀标签（如 epoch6，防止多次测不同 epoch 互相覆盖 test_*.json）",
    )

    # === 同屏对比模式参数 ===
    parser.add_argument(
        "--compare",
        action="store_true",
        help="切换到 Base vs Adapter 同屏抽样对比模式（默认加载 <output_dir>/last_adapter.pt）",
    )
    parser.add_argument("--split", type=str, default="test", help="--compare 模式的抽样划分：train / test（默认 test）")
    parser.add_argument("--num_samples", type=int, default=5, help="--compare 模式下抽取前 N 条样本对比")
    parser.add_argument("--indices", type=str, default=None, help="--compare 模式下指定样本下标，如 0,3,10")
    parser.add_argument("--image", type=str, default=None, help="自定义医学图像路径（自动进入同屏对比，需配 --question）")
    parser.add_argument("--question", type=str, default=None, help="自定义提问文本")

    # === 集成 DeepSeek LLM-Judge 参数 ===
    parser.add_argument(
        "--use_llm_judge",
        action="store_true",
        help="批量模式下对规则未命中的 OPEN 题跑 DeepSeek 复核；--compare 模式下实时打印 Base/Ours 裁判点评",
    )
    parser.add_argument(
        "--judge_only",
        type=str,
        default=None,
        help="纯 CPU 补评模式：直接传入已保存的 test*_predictions.json 路径，不加载模型也不占 GPU",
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


def _build_overrides(args: argparse.Namespace, default_zero_shot: bool = False) -> dict:
    """收集命令行显式传入的覆盖字段，未传入项保持 config/vqa_rad_config.py 默认值。"""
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
    elif default_zero_shot:
        overrides["exp_name"] = "zero_shot_base"
    return overrides


def _run_judge_step(
    records: list[dict],
    cfg,
    judge_cfg: LLMJudgeConfig,
    output_dir: str,
    prefix: str,
    no_cache: bool,
    dry_run: bool,
    logger: ExperimentLogger,
) -> None:
    """对批量预测记录执行“规则短路 + DeepSeek OPEN 题临床语义复核”并落盘双轨指标。"""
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
    logger.log(f"VQA-RAD LLM-Judge 完成 [test] -> {format_judge_metrics(judge_metrics)}")
    logger.save_json(judge_metrics, filename=f"{prefix}_judge_metrics.json")
    logger.save_json(judged_records, filename=f"{prefix}_judge_predictions.json")


def run_judge_only_mode(args: argparse.Namespace) -> None:
    """模式 A（纯 CPU）：直接读取已有预测 JSON 执行 DeepSeek 复核，完全不碰 GPU/PyTorch。"""
    pred_path = Path(args.judge_only).resolve()
    assert pred_path.is_file(), f"找不到预测结果文件: {pred_path}"

    cfg = get_config("vqa_rad", **({"log_dir": args.log_dir} if args.log_dir else {}))
    prefix, split, inferred_exp, inferred_seed = infer_pred_meta(str(pred_path))
    exp_name = args.exp_name or inferred_exp
    seed = args.seed if args.seed is not None else inferred_seed
    output_dir = str(pred_path.parent)

    with open(pred_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    assert isinstance(records, list) and len(records) > 0, f"预测文件为空或格式非法: {pred_path}"

    log_name = build_log_filename(
        stage="judge", dataset="vqa_rad", exp_name=exp_name, seed=seed, split=split, lang=cfg.lang
    )
    logger = ExperimentLogger(
        output_dir=output_dir, enabled=True, log_dir=cfg.get_log_dir(ROOT_DIR), log_name=log_name
    )
    logger.log(f"启动 VQA-RAD 纯 CPU 补评模式 | pred_file={pred_path}")
    logger.log(f"日志文件: {logger.project_log_file}")

    _run_judge_step(
        records=records,
        cfg=cfg,
        judge_cfg=_build_judge_config(args),
        output_dir=output_dir,
        prefix=prefix,
        no_cache=args.no_cache,
        dry_run=args.dry_run,
        logger=logger,
    )


def run_compare_mode(args: argparse.Namespace) -> None:
    """模式 B（单卡同屏对比）：加载一份底座 + Adapter，同屏对比 Base vs Ours 回答。"""
    silence_progress_bars()
    from PIL import Image
    import torch
    from data import build_dataset

    assert torch.cuda.is_available(), "单卡推理对比需要可用 CUDA 设备"
    device = torch.device("cuda:0")

    judge_client = None
    if args.use_llm_judge and args.image is None:
        judge_client = DeepSeekJudgeClient(_build_judge_config(args))

    cfg = get_config("vqa_rad", **_build_overrides(args, default_zero_shot=False))
    seed_everything(cfg.seed)
    # VQA-RAD 无验证集不产生 best_adapter.pt，同屏对比默认读取最终 last_adapter.pt
    ckpt_path = args.ckpt or os.path.join(cfg.get_output_dir(), "last_adapter.pt")

    split_tag = "custom" if args.image is not None else args.split
    log_name = build_log_filename(
        stage="infer_compare",
        dataset="vqa_rad",
        exp_name=cfg.exp_name,
        seed=cfg.seed,
        split=split_tag,
        lang=cfg.lang,
    )
    logger = ExperimentLogger(
        output_dir=args.output_dir or cfg.get_output_dir(),
        enabled=True,
        log_dir=cfg.get_log_dir(ROOT_DIR),
        log_name=log_name,
    )
    visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    gpu_name = torch.cuda.get_device_name(device)
    logger.log(
        f"启动 VQA-RAD 同屏对比 | split={split_tag} | exp={cfg.exp_name} | "
        f"seed={cfg.seed} | CUDA_VISIBLE_DEVICES={visible_gpus} ({gpu_name}) | "
        f"LLM_Judge={'ON' if judge_client else 'OFF'}"
    )
    logger.log(f"日志文件: {logger.project_log_file}")

    processor, model, injector, collator = load_infer_model(cfg, ckpt_path=ckpt_path, device_index=0)

    samples: list[dict] = []
    if args.image is not None:
        assert args.question is not None and args.question.strip(), "传入 --image 时必须同时提供 --question"
        assert os.path.isfile(args.image), f"输入图像不存在: {args.image}"
        with Image.open(args.image) as img:
            rgb_img = img.convert("RGB")
        samples.append(
            {
                "id": "custom_0",
                "image": rgb_img,
                "question": args.question.strip(),
                "answer": "(N/A)",
                "category": "CUSTOM",
                "meta": {"image_path": args.image},
            }
        )
    else:
        dataset = build_dataset(cfg, split=args.split)
        if args.indices is not None:
            idxs = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
        else:
            idxs = list(range(min(args.num_samples, len(dataset))))
        for idx in idxs:
            assert 0 <= idx < len(dataset), f"样本下标越界: {idx} (总数 {len(dataset)})"
            samples.append(dataset[idx])

    logger.log("=" * 88)
    logger.log(f"VQA-RAD Base vs Q-DS-MSConv 同屏对比 | ckpt={ckpt_path} | samples={len(samples)}")
    logger.log("=" * 88)
    for idx, sample in enumerate(samples, start=1):
        base_pred, ours_pred = compare_one_sample(
            model=model,
            processor=processor,
            injector=injector,
            collator=collator,
            sample=sample,
            device=device,
            max_new_tokens=cfg.max_new_tokens,
        )
        logger.log(f"[{idx}/{len(samples)}] ID: {sample['id']} | Category: {sample['category']}")
        logger.log(f"  Question : {sample['question']}")
        logger.log(f"  GT Answer: {sample['answer']}")
        if judge_client is not None:
            base_verdict = judge_single_prediction(
                sample, base_pred, cfg.judge_system_prompt, cfg.judge_target_categories, judge_client
            )
            ours_verdict = judge_single_prediction(
                sample, ours_pred, cfg.judge_system_prompt, cfg.judge_target_categories, judge_client
            )
            logger.log(f"  Base Pred: {base_pred}  | Judge: {base_verdict}")
            logger.log(f"  Ours Pred: {ours_pred}  | Judge: {ours_verdict}")
        else:
            logger.log(f"  Base Pred: {base_pred}")
            logger.log(f"  Ours Pred: {ours_pred}")
        logger.log("-" * 88)


def run_batch_test_mode(args: argparse.Namespace) -> None:
    """模式 C（默认，单卡官方测试集批量推理与量化评测）：支持 Zero-Shot Base 或 Adapter 权重。"""
    silence_progress_bars()
    import torch
    from torch.utils.data import DataLoader, Subset
    from data import QwenVLCollator, build_dataset

    assert torch.cuda.is_available(), "单卡官方测试集推理需要可用 CUDA 设备"
    device = torch.device("cuda:0")

    judge_cfg = _build_judge_config(args) if args.use_llm_judge else None
    if judge_cfg is not None:
        judge_cfg.validate()

    cfg = get_config("vqa_rad", **_build_overrides(args, default_zero_shot=(args.ckpt is None)))
    seed_everything(cfg.seed)

    prefix = f"test_{args.tag}" if args.tag else "test"
    output_dir = args.output_dir or cfg.get_output_dir()
    log_name = build_log_filename(
        stage="infer", dataset="vqa_rad", exp_name=cfg.exp_name, seed=cfg.seed, split=prefix, lang=cfg.lang
    )
    logger = ExperimentLogger(
        output_dir=output_dir, enabled=True, log_dir=cfg.get_log_dir(ROOT_DIR), log_name=log_name
    )
    logger.save_config(cfg, filename=f"{prefix}_config.json")

    visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    gpu_name = torch.cuda.get_device_name(device)
    mode_tag = f"Adapter({args.ckpt})" if args.ckpt else "Zero-Shot Base"
    logger.log(
        f"启动 VQA-RAD 官方测试集推理评测 | exp={cfg.exp_name} | seed={cfg.seed} | "
        f"CUDA_VISIBLE_DEVICES={visible_gpus} ({gpu_name}) | mode={mode_tag}"
    )
    logger.log(f"日志文件: {logger.project_log_file}")

    processor, model, injector, arch_info = load_eval_model(cfg, ckpt_path=args.ckpt, device_index=0)
    if arch_info is not None:
        logger.log(
            f"已加载 Adapter 权重 | params={arch_info['trainable_params']:,} | "
            f"use_spatial_gate={arch_info['use_spatial_gate']}"
        )

    dataset = build_dataset(cfg, split="test")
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

    metrics, records = generate_predictions(
        model=model,
        processor=processor,
        dataloader=dataloader,
        device=device,
        max_new_tokens=cfg.max_new_tokens,
        injector=injector,
        logger=logger,
    )
    logger.log(f"VQA-RAD 规则评测完成 [test] -> {format_metrics(metrics)}")
    logger.save_json(metrics, filename=f"{prefix}_metrics.json")
    logger.save_json(records, filename=f"{prefix}_predictions.json")

    if judge_cfg is not None:
        _run_judge_step(
            records=records,
            cfg=cfg,
            judge_cfg=judge_cfg,
            output_dir=output_dir,
            prefix=prefix,
            no_cache=args.no_cache,
            dry_run=False,
            logger=logger,
        )


def main() -> None:
    args = parse_args()
    if args.judge_only is not None:
        run_judge_only_mode(args)
    elif args.compare or args.image is not None:
        run_compare_mode(args)
    else:
        run_batch_test_mode(args)


if __name__ == "__main__":
    main()
