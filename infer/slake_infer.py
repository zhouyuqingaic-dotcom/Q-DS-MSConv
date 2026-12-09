"""SLAKE 医学 VQA 单卡 Base vs Adapter 同屏对比脚本（支持集成 DeepSeek 裁判点评）。

职责：
    从上到下线性呈现 SLAKE 同屏对比推理流程：
    1. 仅加载一份冻结 Qwen3-VL-8B 底座并挂载已训练的 Q-DS-MSConv Adapter；
    2. 从 SLAKE 数据集抽样（或传入 `--image` + `--question` 自定义医学图像提问）；
    3. 同屏打印 Ground Truth / Base Pred / Ours Pred；
    4. 可选开启 `--use_llm_judge`，实时用 DeepSeek 对 Base 与 Ours 的回答同屏打分并给出临床理由。
输入：
    单卡启动示例：
    CUDA_VISIBLE_DEVICES=4 python infer/slake_infer.py \
      --ckpt outputs/slake/v2p_base_seed42/best_adapter.pt --num_samples 5 [--use_llm_judge]
输出：
    在终端与 `logs/infer_slake_...log` 同屏打印逐条对比结果。
"""

import argparse
import os
from pathlib import Path
import sys

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from PIL import Image
import torch

from config import LLMJudgeConfig, get_config
from data import build_dataset
from infer.base_infer import compare_one_sample, judge_single_prediction, load_infer_model
from utils import (
    DeepSeekJudgeClient,
    ExperimentLogger,
    build_log_filename,
    seed_everything,
    silence_progress_bars,
)


def parse_args() -> argparse.Namespace:
    """解析 SLAKE 同屏对比推理命令行参数（未传入项默认直接读取 config/slake_config.py）。"""
    parser = argparse.ArgumentParser(description="SLAKE 单卡 Base vs Adapter 同屏对比推理")
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Adapter 增量权重路径（默认自动指向 <output_dir>/best_adapter.pt）",
    )
    parser.add_argument("--split", type=str, default="test", help="抽样划分：train / val / test")
    parser.add_argument("--lang", type=str, default=None, help="语种过滤：en / zh / all（默认读 SlakeConfig）")
    parser.add_argument("--exp_name", type=str, default=None, help="覆盖实验名称（默认读 SlakeConfig）")
    parser.add_argument("--seed", type=int, default=None, help="覆盖随机种子（默认读 SlakeConfig）")
    parser.add_argument("--output_root", type=str, default=None, help="覆盖产物根目录（默认读 SlakeConfig）")
    parser.add_argument("--log_dir", type=str, default=None, help="覆盖日志目录（默认读 SlakeConfig）")
    parser.add_argument("--num_samples", type=int, default=5, help="从 SLAKE 抽取前 N 条样本对比")
    parser.add_argument("--indices", type=str, default=None, help="指定样本下标，逗号分隔，如 0,3,10")
    parser.add_argument("--image", type=str, default=None, help="自定义医学图像路径（需配 --question）")
    parser.add_argument("--question", type=str, default=None, help="自定义提问文本")
    parser.add_argument("--max_new_tokens", type=int, default=None, help="最大生成 token 数（默认读 SlakeConfig）")
    parser.add_argument(
        "--use_llm_judge",
        action="store_true",
        help="可选：同屏调用 DeepSeek 对 Base 与 Ours 的预测给出三档评分与理由（需先 export DEEPSEEK_API_KEY）",
    )
    parser.add_argument("--judge_model", type=str, default=None, help="覆盖裁判模型名（默认读 DEEPSEEK_MODEL）")
    return parser.parse_args()


def main() -> None:
    silence_progress_bars()
    args = parse_args()
    assert torch.cuda.is_available(), "单卡推理对比需要可用 CUDA 设备"
    device = torch.device("cuda:0")

    # === 1. 初始化 SLAKE 配置、日志器与可选 DeepSeek 裁判客户端 ===
    judge_client = None
    if args.use_llm_judge and args.image is None:
        judge_cfg = LLMJudgeConfig()
        if args.judge_model:
            judge_cfg.model_name = args.judge_model
        # 在加载 8B 模型前先校验 API Key，避免加载完模型才报错
        judge_client = DeepSeekJudgeClient(judge_cfg)

    overrides: dict = {}
    if args.exp_name is not None:
        overrides["exp_name"] = args.exp_name
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.output_root is not None:
        overrides["output_root"] = args.output_root
    if args.log_dir is not None:
        overrides["log_dir"] = args.log_dir
    if args.lang is not None:
        overrides["lang"] = args.lang
    if args.max_new_tokens is not None:
        overrides["max_new_tokens"] = args.max_new_tokens

    cfg = get_config("slake", **overrides)
    seed_everything(cfg.seed)
    ckpt_path = args.ckpt or os.path.join(cfg.get_output_dir(), "best_adapter.pt")

    split_tag = "custom" if args.image is not None else args.split
    log_name = build_log_filename(
        stage="infer", dataset="slake", exp_name=cfg.exp_name, seed=cfg.seed, split=split_tag, lang=cfg.lang
    )
    logger = ExperimentLogger(
        output_dir=cfg.get_output_dir(),
        enabled=True,
        log_dir=cfg.get_log_dir(ROOT_DIR),
        log_name=log_name,
    )
    visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    gpu_name = torch.cuda.get_device_name(device)
    logger.log(
        f"启动 SLAKE 同屏对比 | lang={cfg.lang} | split={split_tag} | exp={cfg.exp_name} | "
        f"seed={cfg.seed} | CUDA_VISIBLE_DEVICES={visible_gpus} ({gpu_name}) | "
        f"LLM_Judge={'ON' if judge_client else 'OFF'}"
    )
    logger.log(f"日志文件: {logger.project_log_file}")

    # === 2. 加载单卡底座 + Adapter 增量权重 ===
    processor, model, injector, collator = load_infer_model(cfg, ckpt_path=ckpt_path, device_index=0)

    # === 3. 准备待对比样本（支持自定义图像或 SLAKE 数据集抽样） ===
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

    # === 4. 逐条同屏对比 Base vs Ours（可选附带 DeepSeek 裁判打分与理由） ===
    logger.log("=" * 88)
    logger.log(f"SLAKE Base vs Q-DS-MSConv 同屏对比 | ckpt={ckpt_path} | samples={len(samples)}")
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


if __name__ == "__main__":
    main()
