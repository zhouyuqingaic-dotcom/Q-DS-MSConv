"""配置注册表与统一工厂入口。

职责：
    按数据集名称返回对应的配置实例，并支持命令行或脚本以关键字参数覆盖字段。
输入：
    name (str): 已注册的数据集名称（如 "slake"）；
    **overrides: 合法的配置字段覆盖项。
输出：
    BaseConfig: 对应领域的配置实例。
"""

from config.base_config import BaseConfig
from config.ds_config import build_ds_config
from config.llm_config import LLMJudgeConfig
from config.pathvqa_config import PathVQAConfig
from config.slake_config import SlakeConfig
from config.vqa_rad_config import VqaRadConfig

CONFIG_REGISTRY: dict[str, type[BaseConfig]] = {
    "slake": SlakeConfig,
    "vqa_rad": VqaRadConfig,
    "pathvqa": PathVQAConfig,
}


def get_config(name: str, **overrides) -> BaseConfig:
    """按数据集名称构建配置对象，对未知数据集或非法字段立即断言报错。"""
    key = name.strip().lower().replace("-", "_")
    assert key in CONFIG_REGISTRY, (
        f"未注册的数据集配置: '{name}'，当前可选: {sorted(CONFIG_REGISTRY.keys())}"
    )
    cfg = CONFIG_REGISTRY[key]()
    for field_name, value in overrides.items():
        assert hasattr(cfg, field_name), (
            f"配置 {cfg.__class__.__name__} 不存在字段 '{field_name}'，请检查拼写"
        )
        setattr(cfg, field_name, value)
    return cfg


__all__ = [
    "BaseConfig",
    "SlakeConfig",
    "VqaRadConfig",
    "PathVQAConfig",
    "LLMJudgeConfig",
    "CONFIG_REGISTRY",
    "get_config",
    "build_ds_config",
]
