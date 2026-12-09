"""多领域 VQA 数据集注册表与统一构建入口。

职责：
    通过 `DATASET_REGISTRY` 解耦数据集名称与实现类，使上层训练/评测入口无需写任何 `if dataset == ...`。
输入：
    cfg (BaseConfig): 领域配置对象；
    split (str): 逻辑划分名（`"train"` / `"val"` / `"test"`）。
输出：
    BaseVQADataset: 对应领域与划分的数据集实例。
"""

from config.base_config import BaseConfig
from data.base import BaseVQADataset, QwenVLCollator
from data.slake import SlakeDataset

DATASET_REGISTRY: dict[str, type[BaseVQADataset]] = {
    "slake": SlakeDataset,
}


def build_dataset(cfg: BaseConfig, split: str) -> BaseVQADataset:
    """根据配置中的 dataset_name 构建对应 VQA 数据集实例。"""
    key = cfg.dataset_name.strip().lower()
    assert key in DATASET_REGISTRY, (
        f"未注册的数据集实现: '{cfg.dataset_name}'，当前可选: {sorted(DATASET_REGISTRY.keys())}"
    )
    return DATASET_REGISTRY[key](cfg=cfg, split=split)


__all__ = ["BaseVQADataset", "QwenVLCollator", "SlakeDataset", "DATASET_REGISTRY", "build_dataset"]
