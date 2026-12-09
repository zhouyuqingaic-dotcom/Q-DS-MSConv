"""SLAKE 医学 VQA 数据集纯解析器。

职责：
    读取 SLAKE 1.0 原始 JSON 与 `imgs/` 图像，按配置语种（en/zh/all）过滤，
    并将每条样本映射为项目统一的 6 字段 VQA 协议字典。
输入：
    cfg (BaseConfig): 包含 `data_root`、`train_split`/`val_split`/`test_split`、`lang` 的配置对象；
    split (str): 逻辑划分名 `"train"` / `"val"` / `"test"`（也可直接传 `"validate"`）。
输出：
    提供 `SlakeDataset(BaseVQADataset)`，每次 `__getitem__` 返回严格校验的 6 字段字典。
"""

import json
import os
from typing import Any

from PIL import Image

from config.base_config import BaseConfig
from data.base import BaseVQADataset


class SlakeDataset(BaseVQADataset):
    """SLAKE 1.0 医学影像 VQA 数据集（统一映射为 6 字段协议）。"""

    def __init__(self, cfg: BaseConfig, split: str) -> None:
        super().__init__()
        split_map = {
            "train": cfg.train_split,
            "val": cfg.val_split,
            "validate": cfg.val_split,
            "test": cfg.test_split,
        }
        assert split in split_map, f"不支持的 split='{split}'，可选: {sorted(split_map.keys())}"
        assert cfg.lang in ("en", "zh", "all"), f"SLAKE lang 仅支持 en/zh/all，收到 '{cfg.lang}'"

        json_path = os.path.join(cfg.data_root, f"{split_map[split]}.json")
        self.img_root = os.path.join(cfg.data_root, "imgs")
        assert os.path.isfile(json_path), f"SLAKE 标注文件不存在: {json_path}"
        assert os.path.isdir(self.img_root), f"SLAKE 图像目录不存在: {self.img_root}"

        with open(json_path, "r", encoding="utf-8") as f:
            raw_items: list[dict[str, Any]] = json.load(f)

        # 过滤语种，并剔除原始数据集中缺失 question / answer 的脏标注（如 SLAKE train.json 的 qid=1622 空答案）
        self.samples: list[dict[str, Any]] = []
        self.skipped_invalid_count: int = 0
        for item in raw_items:
            if cfg.lang != "all" and item.get("q_lang") != cfg.lang:
                continue
            q_text = str(item.get("question", "")).strip()
            a_text = str(item.get("answer", "")).strip()
            if not q_text or not a_text:
                self.skipped_invalid_count += 1
                continue
            self.samples.append(item)
        assert len(self.samples) > 0, f"过滤后 SLAKE 样本为空: split={split}, lang={cfg.lang}"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.samples[idx]
        img_path = os.path.join(self.img_root, item["img_name"])
        assert os.path.isfile(img_path), f"SLAKE 图像文件缺失: {img_path}"

        # 医学影像可能为单通道灰度图，统一转为 RGB 保证视觉编码器输入一致
        with Image.open(img_path) as img:
            rgb_image = img.convert("RGB")

        sample = {
            "id": f"slake_{item['qid']}",
            "image": rgb_image,
            "question": str(item["question"]).strip(),
            "answer": str(item["answer"]).strip(),
            "category": str(item["answer_type"]).strip().upper(),
            "meta": {
                "img_id": item.get("img_id"),
                "img_name": item.get("img_name"),
                "q_lang": item.get("q_lang"),
                "modality": item.get("modality"),
                "location": item.get("location"),
                "content_type": item.get("content_type"),
            },
        }
        return self.validate_sample(sample)
