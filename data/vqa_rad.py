"""VQA-RAD 医学放射影像 VQA 数据集纯解析器。

职责：
    读取 `/home/yuqing/Datas/VQA-RAD` 下的 JSONL 标注（`train.jsonl` 与 `test_official.jsonl`）
    与 `images/` 图像，将每条样本映射为项目统一的 6 字段 VQA 协议字典。
    注意：VQA-RAD 没有官方验证集，若误传 `split="val"` 会立即断言提醒。
输入：
    cfg (BaseConfig): 包含 `data_root`、`train_split`、`test_split` 的配置对象；
    split (str): 逻辑划分名 `"train"` 或 `"test"`（也支持直接传 `"test_official"`）。
输出：
    提供 `VqaRadDataset(BaseVQADataset)`，每次 `__getitem__` 返回严格校验的 6 字段字典。
"""

import json
import os
from typing import Any

from PIL import Image

from config.base_config import BaseConfig
from data.base import BaseVQADataset


class VqaRadDataset(BaseVQADataset):
    """VQA-RAD 医学放射影像 VQA 数据集（无验证集，统一映射为 6 字段协议）。"""

    def __init__(self, cfg: BaseConfig, split: str) -> None:
        super().__init__()
        assert split not in ("val", "validate"), (
            "VQA-RAD 没有官方验证集，请仅使用 split='train' 或 split='test'。"
        )
        split_map = {
            "train": cfg.train_split,
            "test": cfg.test_split,
            "test_official": cfg.test_split,
        }
        assert split in split_map, f"不支持的 split='{split}'，可选: {sorted(split_map.keys())}"

        self.split = "train" if split == "train" else "test"
        jsonl_path = os.path.join(cfg.data_root, f"{split_map[split]}.jsonl")
        self.img_root = os.path.join(cfg.data_root, "images")
        assert os.path.isfile(jsonl_path), f"VQA-RAD 标注文件不存在: {jsonl_path}"
        assert os.path.isdir(self.img_root), f"VQA-RAD 图像目录不存在: {self.img_root}"

        # 逐行解析 JSONL，并剔除任何缺失 question / answer 的脏标注
        self.samples: list[dict[str, Any]] = []
        self.skipped_invalid_count: int = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                q_text = str(item.get("question", "")).strip()
                a_text = str(item.get("answer", "")).strip()
                if not q_text or not a_text:
                    self.skipped_invalid_count += 1
                    continue
                self.samples.append(item)

        assert len(self.samples) > 0, f"VQA-RAD 样本为空: {jsonl_path}"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.samples[idx]
        img_name = str(item["image_name"]).strip()
        img_path = os.path.join(self.img_root, img_name)
        assert os.path.isfile(img_path), f"VQA-RAD 图像文件缺失: {img_path}"

        # 放射影像可能为单通道灰度图，统一转为 RGB 保证视觉编码器输入一致
        with Image.open(img_path) as img:
            rgb_image = img.convert("RGB")

        question = str(item["question"]).strip()
        answer = str(item["answer"]).strip()

        # test_official.jsonl 含官方 answer_type (CLOSED/OPEN)；train.jsonl 无此字段时按 yes/no 兜底归类
        raw_cat = str(item.get("answer_type", "")).strip().upper()
        if raw_cat in ("CLOSED", "OPEN"):
            category = raw_cat
        else:
            category = "CLOSED" if answer.lower() in ("yes", "no") else "OPEN"

        sample_idx = item.get("index", idx)
        sample = {
            "id": f"vqarad_{self.split}_{sample_idx}",
            "image": rgb_image,
            "question": question,
            "answer": answer,
            "category": category,
            "meta": {
                "qid": item.get("qid"),
                "image_name": img_name,
                "official_image_name": item.get("official_image_name"),
                "image_organ": item.get("image_organ"),
                "question_type": item.get("question_type"),
                "phrase_type": item.get("phrase_type"),
            },
        }
        return self.validate_sample(sample)
