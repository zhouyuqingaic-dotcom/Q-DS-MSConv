"""大语言模型裁判（LLM-as-a-Judge）API 连接配置。

职责：
    集中管理 DeepSeek（及任意 OpenAI 兼容接口）的访问地址、模型名、采样参数、
    超时/重试策略与并发线程数，严格通过环境变量读取 API Key，杜绝硬编码泄露风险。
输入：
    实例化时自动读取环境变量（如 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL`），
    也支持在代码或命令行中显式传入字段覆盖默认值。
输出：
    提供 `LLMJudgeConfig` 数据类，以及 `validate()` 强校验与 `to_safe_dict()` 脱敏序列化方法。
"""

from dataclasses import asdict, dataclass, field
import os


def _env_str(name: str, default: str) -> str:
    """读取字符串环境变量并去除首尾空白。"""
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    """读取整型环境变量。"""
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    """读取浮点型环境变量。"""
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


@dataclass
class LLMJudgeConfig:
    """DeepSeek / OpenAI 兼容裁判接口配置（禁止在源码中硬编码 API Key）。"""

    # === 1. API 连接信息（使用 default_factory 保证实例化时实时读取环境变量） ===
    base_url: str = field(
        default_factory=lambda: _env_str("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    )
    api_key: str = field(default_factory=lambda: _env_str("DEEPSEEK_API_KEY", ""))
    model_name: str = field(
        default_factory=lambda: _env_str("DEEPSEEK_MODEL", "deepseek-v4-flash")
    )

    # === 2. 确定性裁判解码参数 ===
    # 温度固定 0.0 保证多次评测结果尽可能一致；max_tokens=512 防止复杂病理/医学边界题理由过长导致 JSON 截断
    temperature: float = field(default_factory=lambda: _env_float("DEEPSEEK_TEMPERATURE", 0.0))
    max_tokens: int = field(default_factory=lambda: _env_int("DEEPSEEK_MAX_TOKENS", 512))
    # DeepSeek V4 默认开启 thinking 思维链，裁判场景显式关闭以提速并确保纯 JSON 输出
    disable_thinking: bool = True

    # === 3. 网络容错与并发控制 ===
    timeout_seconds: float = field(
        default_factory=lambda: _env_float("DEEPSEEK_TIMEOUT_SECONDS", 60.0)
    )
    retries: int = field(default_factory=lambda: _env_int("DEEPSEEK_RETRIES", 5))
    retry_seconds: float = field(default_factory=lambda: _env_float("DEEPSEEK_RETRY_SECONDS", 2.0))
    max_workers: int = field(default_factory=lambda: _env_int("DEEPSEEK_MAX_WORKERS", 8))

    def validate(self) -> None:
        """发起外部 API 请求前做快速失败校验，避免跑了一半才发现 Key 或参数非法。"""
        assert self.api_key, (
            "未检测到 DEEPSEEK_API_KEY 环境变量！请先在终端执行：\n"
            "  export DEEPSEEK_API_KEY='你的真实Key'\n"
            "（切勿把真实 API Key 硬编码进任何代码或配置文件中）"
        )
        assert self.base_url.startswith(("http://", "https://")), (
            f"base_url 必须以 http:// 或 https:// 开头，当前为: {self.base_url}"
        )
        assert self.model_name, "model_name 不能为空"
        assert self.retries >= 1, f"retries 必须 >= 1，当前为: {self.retries}"
        assert self.max_workers >= 1, f"max_workers 必须 >= 1，当前为: {self.max_workers}"

    def to_safe_dict(self) -> dict:
        """导出可安全写入日志或 JSON 快照的配置字典（自动脱敏 api_key）。"""
        data = asdict(self)
        data["api_key"] = "***REDACTED***" if self.api_key else ""
        return data

