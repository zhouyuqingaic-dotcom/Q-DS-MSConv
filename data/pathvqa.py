"""PathVQA 病理显微影像 VQA 数据集纯解析器（直读本地 HuggingFace Parquet）。

职责：
    直接从 `/home/yuqing/Datas/PathVQA_hf/data/{train,validation,test}-*.parquet` 读取
    样本，将内嵌图像字节流与问答提取为纯 Python 列表并立即释放 PyArrow 表（避免 PyArrow
    C++ 线程池在多卡 `DataLoader(num_workers>0)` `fork()` 时产生线程锁争用与卡顿），
    再在 `__getitem__` 中惰性解码图像并强制转为 RGB（兼容约 25% CMYK 教材图）。
输入：
    cfg (BaseConfig): 包含 `data_root`、`train_split`、`val_split`、`test_split` 的配置对象；
    split (str): 逻辑划分名 `"train"` / `"val"`（兼容 `"validation"`）/ `"test"`。
输出：
    提供 `PathVQADataset(BaseVQADataset)`，每次 `__getitem__` 返回严格校验的 6 字段字典。
"""

import glob
import io
import os
from typing import Any

from PIL import Image
import pyarrow.parquet as pq

from config.base_config import BaseConfig
from data.base import BaseVQADataset


class PathVQADataset(BaseVQADataset):
    """PathVQA 病理显微影像 VQA 数据集（统一映射为 6 字段协议）。"""

    def __init__(self, cfg: BaseConfig, split: str) -> None:
        super().__init__()
        split_map = {
            "train": cfg.train_split,
            "val": cfg.val_split,
            "validation": cfg.val_split,
            "test": cfg.test_split,
        }
        assert split in split_map, f"不支持的 split='{split}'，可选: {sorted(split_map.keys())}"

        self.split = "val" if split in ("val", "validation") else split
        parquet_prefix = split_map[split]
        data_dir = os.path.join(cfg.data_root, "data")
        assert os.path.isdir(data_dir), f"PathVQA Parquet 目录不存在: {data_dir}"

        parquet_files = sorted(glob.glob(os.path.join(data_dir, f"{parquet_prefix}-*.parquet")))
        assert len(parquet_files) > 0, (
            f"未找到 PathVQA 划分 '{parquet_prefix}' 的 Parquet 分片: {data_dir}/{parquet_prefix}-*.parquet"
        )

        # 关闭 PyArrow 内部多线程并转存为纯 Python 列表，避免 DataLoader fork 子进程时发生 C++ 线程池锁争用
        self._samples: list[tuple[int, bytes, Any, str, str]] = []
        self.skipped_invalid_count: int = 0
        row_idx = 0
        for fp in parquet_files:
            table = pq.read_table(fp, columns=["image", "question", "answer"], use_threads=False)
            images = table["image"].to_pylist()
            questions = table["question"].to_pylist()
            answers = table["answer"].to_pylist()
            del table

            for img_struct, q_raw, a_raw in zip(images, questions, answers):
                q_text = "" if q_raw is None else str(q_raw).strip()
                a_text = "" if a_raw is None else str(a_raw).strip()
                img_bytes = img_struct.get("bytes") if isinstance(img_struct, dict) else None
                if not q_text or not a_text or not img_bytes:
                    self.skipped_invalid_count += 1
                else:
                    self._samples.append((row_idx, img_bytes, img_struct.get("path"), q_text, a_text))
                row_idx += 1

        assert len(self._samples) > 0, f"PathVQA 有效样本为空: {data_dir}/{parquet_prefix}-*.parquet"

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        orig_idx, img_bytes, img_name, question, answer = self._samples[idx]

        # PathVQA 约 25%~30% 图像为出版教材 CMYK 色彩模式，必须统一转为 RGB
        with Image.open(io.BytesIO(img_bytes)) as img:
            rgb_image = img.convert("RGB")

        # PathVQA 官方协议按 yes/no 划分 CLOSED / OPEN
        category = "CLOSED" if answer.lower() in ("yes", "no") else "OPEN"

        sample = {
            "id": f"pathvqa_{self.split}_{orig_idx}",
            "image": rgb_image,
            "question": question,
            "answer": answer,
            "category": category,
            "meta": {
                "image_name": img_name,
                "orig_index": orig_idx,
            },
        }
        return self.validate_sample(sample)
