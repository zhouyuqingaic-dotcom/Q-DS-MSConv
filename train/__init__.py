"""训练入口包。

职责：
    导出 `train/base_train.py` 中的共享底层训练积木函数，供各数据集训练脚本复用。
输入：
    无（包级导入模块）。
输出：
    导出 `load_model_and_adapter`、`build_train_val_loaders`、`train_one_epoch`、`distributed_validate`。
"""

from train.base_train import (
    build_train_val_loaders,
    distributed_validate,
    load_model_and_adapter,
    train_one_epoch,
)

__all__ = [
    "load_model_and_adapter",
    "build_train_val_loaders",
    "train_one_epoch",
    "distributed_validate",
]
