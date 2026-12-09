"""多领域 VQA 统一数据集基类与双模式 Qwen3-VL Collator。

职责：
    1. 定义 `BaseVQADataset`，强制所有领域数据集输出统一 6 字段样本字典
       （`id`, `image`, `question`, `answer`, `category`, `meta`），实现核心链路零领域特判；
    2. 定义 `QwenVLCollator`，支持：
       - `train` 模式：右填充（right padding），仅对 assistant 回答段（含 `<|im_end|>`）计算损失，
         其余 system/image/question/header/EOS 后换行与 padding 位置全部置为 `-100`，严防标签泄漏；
       - `eval` / `infer` 模式：左填充（left padding），仅构造到 assistant 生成起始位，对齐批量 `generate()`。
输入：
    processor: `AutoProcessor.from_pretrained(...)` 返回的 Qwen3-VL 处理器；
    system_prompt (str): 来自 `config/<dataset>_config.py` 的领域提示词；
    mode (str): `"train"` / `"eval"` / `"infer"`。
输出：
    `train` 模式返回可直接输入模型前向的张量字典（含 `labels`）；
    `eval` / `infer` 模式返回 `{"model_inputs": ..., "ids": ..., "questions": ..., "answers": ..., "categories": ..., "metas": ...}`。
"""

from typing import Any

from PIL import Image
import torch
from torch.utils.data import Dataset

REQUIRED_SAMPLE_KEYS = ("id", "image", "question", "answer", "category", "meta")


class BaseVQADataset(Dataset):
    """所有 VQA 数据集的统一基类，强制校验 6 字段样本协议。"""

    def validate_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """强校验单条样本满足统一 6 字段协议，缺字段或类型不对立即失败。"""
        assert isinstance(sample, dict), f"样本必须为 dict，实际为 {type(sample)}"
        actual_keys = set(sample.keys())
        expected_keys = set(REQUIRED_SAMPLE_KEYS)
        assert actual_keys == expected_keys, (
            f"样本字段必须严格等于 {sorted(expected_keys)}，实际为 {sorted(actual_keys)}"
        )
        assert isinstance(sample["id"], str) and len(sample["id"]) > 0, "样本 id 须为非空字符串"
        assert isinstance(sample["image"], Image.Image), "样本 image 须为 PIL.Image.Image"
        assert sample["image"].mode == "RGB", f"样本 image 必须转为 RGB 模式，当前为 {sample['image'].mode}"
        assert isinstance(sample["question"], str) and len(sample["question"].strip()) > 0, "question 不能为空"
        assert isinstance(sample["answer"], str) and len(sample["answer"].strip()) > 0, "answer 不能为空"
        assert isinstance(sample["category"], str) and len(sample["category"].strip()) > 0, "category 不能为空"
        assert isinstance(sample["meta"], dict), "meta 须为 dict"
        return sample


def _find_last_subsequence(seq: list[int], sub: list[int]) -> int:
    """在 token 序列中查找子序列最后一次出现的起始下标，找不到返回 -1。"""
    sub_len = len(sub)
    for idx in range(len(seq) - sub_len, -1, -1):
        if seq[idx : idx + sub_len] == sub:
            return idx
    return -1


class QwenVLCollator:
    """面向 Qwen3-VL 的双模式批处理整理器（train 右填充掩码 / eval 左填充生成）。"""

    def __init__(self, processor, system_prompt: str, mode: str = "train") -> None:
        assert mode in ("train", "eval", "infer"), f"mode 仅支持 train/eval/infer，收到 '{mode}'"
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.system_prompt = system_prompt
        self.mode = mode

        # 预先编码 `<|im_start|>assistant\n` 与 `<|im_end|>`，用于单遍批量编码后精准切分监督区
        self.assistant_prefix_ids: list[int] = self.tokenizer.encode(
            "<|im_start|>assistant\n", add_special_tokens=False
        )
        self.im_end_id: int = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        assert len(self.assistant_prefix_ids) > 0, "无法编码 assistant 起始前缀"
        assert isinstance(self.im_end_id, int) and self.im_end_id >= 0, "无法识别 <|im_end|> token"

    def _build_messages(self, sample: dict[str, Any], include_answer: bool) -> list[dict[str, Any]]:
        """构造标准 Qwen3-VL 图文对话消息列表。"""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": sample["question"]},
                ],
            },
        ]
        if include_answer:
            messages.append({"role": "assistant", "content": sample["answer"]})
        return messages

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        """将一个批次的 6 字段样本打包为 Qwen3-VL 输入张量。"""
        assert len(batch) > 0, "batch 不能为空"
        images = [sample["image"] for sample in batch]

        if self.mode == "train":
            texts = [
                self.processor.apply_chat_template(
                    self._build_messages(sample, include_answer=True),
                    tokenize=False,
                    add_generation_prompt=False,
                )
                for sample in batch
            ]
            # 训练阶段固定使用右填充，保证因果注意力与标签位置对应直观无偏移
            self.tokenizer.padding_side = "right"
            inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)

            input_ids: torch.Tensor = inputs["input_ids"]  # [B, L]
            attention_mask: torch.Tensor = inputs["attention_mask"]  # [B, L]
            # 初始化全为 -100，仅放行每条样本的 assistant 回答段 + <|im_end|>
            labels = torch.full_like(input_ids, fill_value=-100)  # [B, L]

            prefix_len = len(self.assistant_prefix_ids)
            for b in range(input_ids.shape[0]):
                valid_len = int(attention_mask[b].sum().item())
                seq = input_ids[b, :valid_len].tolist()
                start_pos = _find_last_subsequence(seq, self.assistant_prefix_ids)
                assert start_pos >= 0, f"训练样本 {batch[b]['id']} 未找到 assistant 起始前缀"

                ans_start = start_pos + prefix_len
                # 查找回答结束后首个 <|im_end|>，将其包含在损失内以教会模型及时停止，忽略尾部换行
                ans_end = -1
                for pos in range(ans_start, valid_len):
                    if seq[pos] == self.im_end_id:
                        ans_end = pos + 1
                        break
                assert ans_end > ans_start, (
                    f"训练样本 {batch[b]['id']} 缺少有效 assistant 回答或 <|im_end|>"
                )
                labels[b, ans_start:ans_end] = input_ids[b, ans_start:ans_end]

            inputs["labels"] = labels
            return dict(inputs)

        # eval / infer 模式：仅构造成 prompt，左填充对齐所有样本的最后一个 token 以支持批量 generate()
        texts = [
            self.processor.apply_chat_template(
                self._build_messages(sample, include_answer=False),
                tokenize=False,
                add_generation_prompt=True,
            )
            for sample in batch
        ]
        self.tokenizer.padding_side = "left"
        model_inputs = dict(self.processor(text=texts, images=images, return_tensors="pt", padding=True))
        return {
            "model_inputs": model_inputs,
            "ids": [sample["id"] for sample in batch],
            "questions": [sample["question"] for sample in batch],
            "answers": [sample["answer"] for sample in batch],
            "categories": [sample["category"] for sample in batch],
            "metas": [sample["meta"] for sample in batch],
        }
