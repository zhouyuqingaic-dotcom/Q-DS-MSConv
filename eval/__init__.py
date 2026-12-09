"""评测入口包。

职责：
    导出 `eval/base_eval.py` 中的单卡评测共享积木函数，供各数据集评测脚本复用。
输入：
    无（包级导入模块）。
输出：
    导出 `load_eval_model`、`generate_predictions` 与 `infer_pred_meta`。
"""

from eval.base_eval import generate_predictions, infer_pred_meta, load_eval_model

__all__ = ["load_eval_model", "generate_predictions", "infer_pred_meta"]
