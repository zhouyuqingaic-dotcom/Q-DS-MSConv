"""领域无关的多类别 VQA 评测指标计算工具。

职责：
    完全不硬编码任何数据集名或类别名，根据样本的 `category` 字段动态分组统计：
    - 每个动态类别的精确匹配准确率（Acc）、Token F1 与样本数；
    - `AA`（Average Accuracy，所有动态类别准确率的等权宏平均）；
    - `OA`（Overall Accuracy，全体样本的加权总准确率）；
    - `Token_F1`（全体样本平均 Token F1，兼容英文按词切分与中文按字切分）。
输入：
    predictions (list[str]): 模型生成的答案文本列表；
    references (list[str]): 标准答案文本列表；
    categories (list[str]): 动态评测类别标签列表（如 CLOSED/OPEN 或 count/area/presence）。
输出：
    dict: 包含 `total`、`OA`、`AA`、`Token_F1` 与 `per_category` 嵌套明细的字典。
"""

from collections import Counter, defaultdict
import re
from typing import Any

# 匹配英文/数字连续词项或单个中日韩统一表意文字，兼容英文与中文 VQA 答案分词
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


def normalize_answer(text: str) -> str:
    """规范化答案文本：转小写、提取有效词元并用单空格连接（自动消除标点与多余空白）。"""
    assert isinstance(text, str), f"答案文本必须为 str，实际为 {type(text)}"
    tokens = _TOKEN_PATTERN.findall(text.lower().strip())
    return " ".join(tokens)


def tokenize_answer(text: str) -> list[str]:
    """将规范化后的答案拆分为词元列表，用于计算 Token F1。"""
    return _TOKEN_PATTERN.findall(text.lower().strip())


def compute_token_f1(prediction: str, reference: str) -> float:
    """计算单条样本的词袋 Token F1（范围 0.0 ~ 1.0）。"""
    pred_tokens = tokenize_answer(prediction)
    ref_tokens = tokenize_answer(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def compute_vqa_metrics(
    predictions: list[str],
    references: list[str],
    categories: list[str],
) -> dict[str, Any]:
    """动态按 category 聚合 VQA 评测指标，输出子类 Acc/F1 + AA + OA + Token_F1。"""
    total = len(predictions)
    assert total > 0, "评测样本数不能为 0"
    assert len(references) == total and len(categories) == total, (
        f"输入长度不一致：pred={total}, ref={len(references)}, cat={len(categories)}"
    )

    cat_correct: dict[str, int] = defaultdict(int)
    cat_f1_sum: dict[str, float] = defaultdict(float)
    cat_count: dict[str, int] = defaultdict(int)

    total_correct = 0
    total_f1 = 0.0

    for pred, ref, cat in zip(predictions, references, categories):
        is_exact = int(normalize_answer(pred) == normalize_answer(ref))
        f1 = compute_token_f1(pred, ref)

        total_correct += is_exact
        total_f1 += f1
        cat_correct[cat] += is_exact
        cat_f1_sum[cat] += f1
        cat_count[cat] += 1

    per_category: dict[str, dict[str, Any]] = {}
    cat_accs: list[float] = []
    for cat in sorted(cat_count.keys()):
        cnt = cat_count[cat]
        acc = cat_correct[cat] / cnt
        f1 = cat_f1_sum[cat] / cnt
        cat_accs.append(acc)
        per_category[cat] = {
            "count": cnt,
            "acc": acc,
            "token_f1": f1,
        }

    return {
        "total": total,
        "OA": total_correct / total,
        "AA": sum(cat_accs) / len(cat_accs),
        "Token_F1": total_f1 / total,
        "per_category": per_category,
    }


def format_metrics(metrics: dict[str, Any]) -> str:
    """将指标字典格式化为单行可读摘要（百分比保留两位小数）。"""
    parts = [
        f"N={metrics['total']}",
        f"OA={metrics['OA'] * 100:.2f}%",
        f"AA={metrics['AA'] * 100:.2f}%",
        f"Token_F1={metrics['Token_F1'] * 100:.2f}%",
    ]
    for cat, stats in metrics["per_category"].items():
        parts.append(f"{cat}_Acc={stats['acc'] * 100:.2f}%({stats['count']})")
    return " | ".join(parts)
