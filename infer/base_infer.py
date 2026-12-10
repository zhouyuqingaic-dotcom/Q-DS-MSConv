"""单卡 Base vs Adapter 同屏推理对比共享底层积木（领域无关）。

职责：
    封装单卡同屏对比时跨数据集共享的底层函数，让各数据集脚本（如 `infer/slake_infer.py`）
    专注展示抽样、对比与可选 LLM 裁判打印主流程：
    1. `load_infer_model`：单卡仅加载一份冻结 Qwen3-VL-8B 底座并挂载 Adapter；
    2. `compare_one_sample`：利用 `injector.disable()` 与 `injector.bind_question()` 在同一份权重上
       先后跑 Base 与 Adapter 推理；
    3. `judge_single_prediction`：对单条推理结果执行“规则短路 + DeepSeek 单条复核”，便于同屏展示打分与理由。
输入：
    由各数据集推理对比脚本（如 `infer/slake_infer.py`）按需调用。
输出：
    无独立命令行入口，仅提供高复用底层函数。
"""

import os
from typing import Any

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from config.base_config import BaseConfig
from data import QwenVLCollator
from model import LoraInjector, QDSMSConvInjector
from utils import build_judge_user_prompt, normalize_answer, parse_judge_response


def load_infer_model(
    cfg: BaseConfig,
    ckpt_path: str,
    device_index: int = 0,
):
    """加载单卡 Qwen3-VL-8B 底座 + Adapter/LoRA 增量权重，并构造推理模式左填充 Collator。"""
    assert os.path.isfile(ckpt_path), f"Adapter 权重文件不存在: {ckpt_path}"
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
        cfg.model_path, dtype=torch.bfloat16, device_map={"": device_index}
    )
    # 贪心推理前清空采样参数，消除 transformers 4.57 无效参数警告
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    if cfg.adapter_type == "lora":
        injector = LoraInjector.from_config(model, processor.tokenizer, cfg)
    elif cfg.adapter_type == "q_ds_msconv":
        injector = QDSMSConvInjector.from_config(model, processor.tokenizer, cfg)
    else:
        raise AssertionError(f"不支持的权重 adapter_type: {cfg.adapter_type}")
    injector.load_adapter(ckpt_path)
    injector.set_eval_mode()
    collator = QwenVLCollator(processor, cfg.system_prompt, mode="infer")
    return processor, model, injector, collator


@torch.no_grad()
def compare_one_sample(
    model: Qwen3VLForConditionalGeneration,
    processor: AutoProcessor,
    injector: QDSMSConvInjector,
    collator: QwenVLCollator,
    sample: dict,
    device: torch.device,
    max_new_tokens: int,
) -> tuple[str, str]:
    """在同一份 8B 底座权重上分别运行 Base（禁用 Adapter）与 Ours（启用 Adapter）并返回两者答案。"""
    pack = collator([sample])
    model_inputs = {k: v.to(device) for k, v in pack["model_inputs"].items()}
    prompt_len = model_inputs["input_ids"].shape[1]

    with injector.disable():
        base_ids = model.generate(**model_inputs, max_new_tokens=max_new_tokens, do_sample=False)
    base_pred = processor.batch_decode(base_ids[:, prompt_len:], skip_special_tokens=True)[0].strip()

    with injector.bind_question(model_inputs["input_ids"]):
        ours_ids = model.generate(**model_inputs, max_new_tokens=max_new_tokens, do_sample=False)
    ours_pred = processor.batch_decode(ours_ids[:, prompt_len:], skip_special_tokens=True)[0].strip()
    return base_pred, ours_pred


def judge_single_prediction(
    sample: dict,
    pred: str,
    judge_system_prompt: str,
    target_categories: tuple[str, ...],
    client: Any,
) -> str:
    """对单条推理结果执行“规则短路 + 可选 DeepSeek 复核”，返回可读的单行评语。"""
    gt_raw = str(sample["answer"])
    gt_norm = normalize_answer(gt_raw)
    pred_norm = normalize_answer(pred)
    if pred_norm == gt_norm:
        return "[correct] 规则精确匹配"

    cat = str(sample["category"])
    if target_categories and cat not in target_categories:
        return f"[incorrect] {cat} 题规则不匹配"

    user_prompt = build_judge_user_prompt(
        question=str(sample["question"]),
        gt_raw=gt_raw,
        gt_norm=gt_norm,
        pred_raw=pred,
        pred_norm=pred_norm,
    )
    parsed = parse_judge_response(client.ask(judge_system_prompt, user_prompt))
    return f"[{parsed['score']}] {parsed['reasoning']}"
