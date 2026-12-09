"""通用工具包导出入口。

职责：
    统一导出分布式通信、评测指标计算与实验日志记录接口。
输入：
    无（包级导入模块）。
输出：
    导出 `utils.dist`、`utils.metrics`、`utils.logger` 中的核心函数与类。
"""

from utils.dist import (
    all_gather_objects,
    all_reduce_mean,
    assert_nccl_env,
    barrier,
    get_rank,
    get_world_size,
    init_distributed,
    is_main_process,
    seed_everything,
)
from utils.llm_judge import (
    DeepSeekJudgeClient,
    build_judge_user_prompt,
    compute_judge_metrics,
    format_judge_metrics,
    parse_judge_response,
    plan_judge_workload,
    run_llm_judge_on_records,
)
from utils.logger import ExperimentLogger, build_log_filename, silence_progress_bars
from utils.metrics import compute_token_f1, compute_vqa_metrics, format_metrics, normalize_answer

__all__ = [
    "assert_nccl_env",
    "init_distributed",
    "get_rank",
    "get_world_size",
    "is_main_process",
    "barrier",
    "all_reduce_mean",
    "all_gather_objects",
    "seed_everything",
    "normalize_answer",
    "compute_token_f1",
    "compute_vqa_metrics",
    "format_metrics",
    "ExperimentLogger",
    "build_log_filename",
    "silence_progress_bars",
    "DeepSeekJudgeClient",
    "build_judge_user_prompt",
    "parse_judge_response",
    "plan_judge_workload",
    "compute_judge_metrics",
    "format_judge_metrics",
    "run_llm_judge_on_records",
]
