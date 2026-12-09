"""推理对比入口包。

职责：
    导出 `infer/base_infer.py` 中的单卡同屏对比共享积木函数，供各数据集推理脚本复用。
输入：
    无（包级导入模块）。
输出：
    导出 `load_infer_model`、`compare_one_sample` 与 `judge_single_prediction`。
"""

from infer.base_infer import compare_one_sample, judge_single_prediction, load_infer_model

__all__ = ["load_infer_model", "compare_one_sample", "judge_single_prediction"]
