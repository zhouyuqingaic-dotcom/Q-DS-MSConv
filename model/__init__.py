"""模型模块对外导出入口。

职责：
    统一导出核心网络 `QDSMSConv`、基础积木块、精确参数量常量与非侵入式挂载器 `QDSMSConvInjector`。
输入：
    无（包级导入模块）。
输出：
    导出 `QDSMSConv`、`QDSMSConvInjector`、`EXACT_PARAMS_BASE`、`EXACT_PARAMS_QSF` 及子模块。
"""

from model.adapter_io import load_adapter_weights, save_adapter_weights
from model.blocks import (
    ImpulseMSConv,
    OffDiagonalWeaver,
    QuestionAttnPool,
    RMSNorm,
    StreamRMSNorm,
)
from model.injector import QDSMSConvInjector
from model.lora_injector import LoraInjector
from model.q_ds_msconv import EXACT_PARAMS_BASE, EXACT_PARAMS_QSF, QDSMSConv

__all__ = [
    "QDSMSConv",
    "QDSMSConvInjector",
    "LoraInjector",
    "EXACT_PARAMS_BASE",
    "EXACT_PARAMS_QSF",
    "RMSNorm",
    "StreamRMSNorm",
    "QuestionAttnPool",
    "OffDiagonalWeaver",
    "ImpulseMSConv",
    "save_adapter_weights",
    "load_adapter_weights",
]
