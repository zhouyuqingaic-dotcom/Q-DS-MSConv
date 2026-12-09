"""领域无关的 LLM-as-a-Judge 语义裁判核心工具（零第三方 SDK 依赖）。

职责：
    面向任意 VQA 数据集的预测记录列表，提供“规则精确匹配短路 + 大模型语义复核”的完整闭环：
    1. `DeepSeekJudgeClient`：基于 Python 标准库 `urllib.request` 请求 OpenAI 兼容接口
       （如 DeepSeek），无需额外安装 `openai` 包，强制 JSON 输出并关闭 V4 默认 thinking；
    2. `build_judge_user_prompt` / `parse_judge_response`：构造双文本（Raw + Normalized）提示词
       并安全解析三档评分（`correct` / `partially_correct` / `incorrect`）；
    3. `run_llm_judge_on_records`：
       - 自动短路：规则精确匹配已通过的样本、或不在 `target_categories` 内的类别（如 CLOSED 题）
         完全不调用 API，既省钱又保证封闭题评分绝对确定；
       - 断点续评：支持 `.jsonl` 缓存文件（按样本 id + 原始答案 + 原始预测联合防脏读），
         网络中断后重跑自动跳过已完成样本，仅重试未完成或曾报错的样本；
       - 并发与纯净日志：支持多线程并发请求，按固定间隔输出里程碑日志，绝不刷屏；
    4. `compute_judge_metrics` / `format_judge_metrics`：动态按 `category` 汇总 Rule vs Judge 双轨指标。
输入：
    records (list[dict]): `eval/base_eval.py` 保存的预测记录列表（含 id/category/question/reference/prediction）；
    judge_system_prompt (str): 来自 `config/<dataset>_config.py` 的领域裁判提示词；
    target_categories (tuple[str, ...]): 需要复核的类别集合（空元组表示复核全部类别）。
输出：
    (judge_metrics, judged_records): 双轨汇总指标字典与逐条附带裁判理由/分数的详细记录列表。
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.request

from config.llm_config import LLMJudgeConfig
from utils.metrics import compute_token_f1, normalize_answer

# 合法的三档裁判分数集合；仅 "correct" 计入最终准确率，"partially_correct" 单独统计便于误差分析
VALID_JUDGE_SCORES = ("correct", "partially_correct", "incorrect")


class DeepSeekJudgeClient:
    """轻量级 OpenAI 兼容裁判客户端（纯标准库实现，内置 JSON 模式与失败重试）。"""

    def __init__(self, cfg: LLMJudgeConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        # 与 openai SDK 保持完全一致的接口路径拼接规则
        self.endpoint = f"{cfg.base_url.rstrip('/')}/chat/completions"

    def ask(self, system_prompt: str, user_prompt: str) -> str:
        """发送单条裁判请求并返回原始文本；超过最大重试次数后返回 'ERROR'。"""
        payload: dict[str, Any] = {
            "model": self.cfg.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            # 强制模型输出合法 JSON 对象，降低解析失败率
            "response_format": {"type": "json_object"},
        }
        # DeepSeek V4 默认开启 thinking 思维链，裁判场景显式关闭以提速并避免干扰 JSON
        if self.cfg.disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.api_key}",
        }

        last_err = ""
        for attempt in range(1, self.cfg.retries + 1):
            try:
                req = urllib.request.Request(
                    self.endpoint, data=body_bytes, headers=headers, method="POST"
                )
                with urllib.request.urlopen(req, timeout=self.cfg.timeout_seconds) as resp:
                    raw_text = resp.read().decode("utf-8")

                data = json.loads(raw_text)
                content = data["choices"][0]["message"].get("content", "")
                # DeepSeek 官方提示 JSON 模式下偶发返回空串，必须纳入重试而非直接判错
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("API 返回了空的 content 内容")
                return content.strip()
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:200]
                last_err = f"HTTP {exc.code}: {err_body}"
            except Exception as exc:
                last_err = str(exc)

            if attempt < self.cfg.retries:
                time.sleep(self.cfg.retry_seconds)

        print(
            f"[LLM-Judge 警告] 连续 {self.cfg.retries} 次请求失败，跳过本条: {last_err}",
            flush=True,
        )
        return "ERROR"


def build_judge_user_prompt(
    question: str,
    gt_raw: str,
    gt_norm: str,
    pred_raw: str,
    pred_norm: str,
) -> str:
    """构造送交 LLM 裁判的 User Prompt（同时提供原始文本与规范化文本，防止去标点丢医学语义）。"""
    return (
        f"Question: {str(question).strip()}\n"
        f"Raw Ground Truth: {str(gt_raw).strip()}\n"
        f"Normalized Ground Truth: {str(gt_norm).strip()}\n"
        f"Raw Prediction: {str(pred_raw).strip()}\n"
        f"Normalized Prediction: {str(pred_norm).strip()}\n\n"
        "Please evaluate the Prediction against the Ground Truth based on the criteria, "
        "and output the raw JSON directly."
    )


def parse_judge_response(response_text: str) -> dict[str, Any]:
    """安全解析裁判返回的 JSON，剥离可能出现的 Markdown 代码块并校验三档分数合法性。"""
    if not response_text or response_text == "ERROR":
        return {"score": "incorrect", "reasoning": "API Request Failed.", "valid": False}

    text = response_text.strip()
    # 兼容模型偶发输出 ```json ... ``` 外壳的情况
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {
            "score": "incorrect",
            "reasoning": f"JSON Decode Error. Raw Output: {text}",
            "valid": False,
        }

    if not isinstance(parsed, dict):
        return {
            "score": "incorrect",
            "reasoning": f"Expected JSON object. Raw Output: {text}",
            "valid": False,
        }

    score = str(parsed.get("score", "")).strip().lower()
    if score not in VALID_JUDGE_SCORES:
        return {
            "score": "incorrect",
            "reasoning": f"Invalid score '{score}'. Raw Output: {text}",
            "valid": False,
        }

    reasoning = str(parsed.get("reasoning", "")).strip() or "No reasoning provided."
    return {"score": score, "reasoning": reasoning, "valid": True}


def _make_cache_key(sample_id: str, gt_raw: str, pred_raw: str) -> str:
    """按 (id, 原始标准答案, 原始预测) 生成指纹键，防止换模型权重重评时误读旧缓存。"""
    raw = f"{sample_id}\n<GT>{gt_raw}\n<PRED>{pred_raw}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _load_judge_cache(cache_path: Optional[str]) -> dict[str, dict[str, str]]:
    """读取已有 `.jsonl` 断点续评缓存（每行一条有效 JSON 裁判记录）。"""
    cache: dict[str, dict[str, str]] = {}
    if not cache_path or not os.path.isfile(cache_path):
        return cache

    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            key = item.get("cache_key")
            score = item.get("score")
            if key and score in VALID_JUDGE_SCORES:
                cache[key] = {
                    "score": score,
                    "reasoning": str(item.get("reasoning", "")),
                }
    return cache


def _should_call_judge(category: str, target_categories: tuple[str, ...]) -> bool:
    """判断当前类别是否需要进入 LLM 复核；target_categories 为空表示全部类别均允许复核。"""
    if not target_categories:
        return True
    return category in target_categories


def plan_judge_workload(
    records: list[dict[str, Any]],
    target_categories: tuple[str, ...] = (),
) -> dict[str, int]:
    """统计零成本短路数量与实际待审样本数（用于 dry_run 费用预估与开跑前日志播报）。"""
    exact_match = 0
    rule_only = 0
    need_judge = 0

    for rec in records:
        gt_norm = normalize_answer(str(rec["reference"]))
        pred_norm = normalize_answer(str(rec["prediction"]))
        if pred_norm == gt_norm:
            exact_match += 1
        elif _should_call_judge(str(rec["category"]), target_categories):
            need_judge += 1
        else:
            rule_only += 1

    return {
        "total": len(records),
        "exact_match_short_circuit": exact_match,
        "rule_only_short_circuit": rule_only,
        "need_llm_judge": need_judge,
    }


def compute_judge_metrics(judged_records: list[dict[str, Any]]) -> dict[str, Any]:
    """基于附带裁判结果的记录列表，动态按 category 汇总 Rule vs LLM-Judge 双轨指标。"""
    total = len(judged_records)
    assert total > 0, "裁判记录列表不能为空"

    cat_count: dict[str, int] = defaultdict(int)
    cat_rule_ok: dict[str, int] = defaultdict(int)
    cat_judge_ok: dict[str, int] = defaultdict(int)
    cat_partial: dict[str, int] = defaultdict(int)
    cat_f1_sum: dict[str, float] = defaultdict(float)
    cat_api_calls: dict[str, int] = defaultdict(int)

    score_counts = {s: 0 for s in VALID_JUDGE_SCORES}
    total_rule_ok = 0
    total_judge_ok = 0
    total_f1 = 0.0
    total_api_calls = 0
    total_cache_hits = 0
    total_api_errors = 0

    for rec in judged_records:
        cat = str(rec["category"])
        rule_ok = int(bool(rec["rule_correct"]))
        judge_score = str(rec["judge_score"])
        judge_ok = int(judge_score == "correct")
        is_partial = int(judge_score == "partially_correct")
        f1 = compute_token_f1(str(rec["prediction"]), str(rec["reference"]))
        source = str(rec["judge_source"])

        cat_count[cat] += 1
        cat_rule_ok[cat] += rule_ok
        cat_judge_ok[cat] += judge_ok
        cat_partial[cat] += is_partial
        cat_f1_sum[cat] += f1
        if source in ("llm_api", "llm_error"):
            cat_api_calls[cat] += 1
            total_api_calls += 1
        if source == "cache":
            total_cache_hits += 1
        if source == "llm_error":
            total_api_errors += 1

        score_counts[judge_score] += 1
        total_rule_ok += rule_ok
        total_judge_ok += judge_ok
        total_f1 += f1

    per_category: dict[str, dict[str, Any]] = {}
    rule_cat_accs: list[float] = []
    judge_cat_accs: list[float] = []
    for cat in sorted(cat_count.keys()):
        cnt = cat_count[cat]
        r_acc = cat_rule_ok[cat] / cnt
        j_acc = cat_judge_ok[cat] / cnt
        rule_cat_accs.append(r_acc)
        judge_cat_accs.append(j_acc)
        per_category[cat] = {
            "count": cnt,
            "rule_acc": r_acc,
            "judge_acc": j_acc,
            "partially_correct_count": cat_partial[cat],
            "partially_correct_rate": cat_partial[cat] / cnt,
            "token_f1": cat_f1_sum[cat] / cnt,
            "api_calls": cat_api_calls[cat],
        }

    return {
        "total": total,
        "rule_OA": total_rule_ok / total,
        "rule_AA": sum(rule_cat_accs) / len(rule_cat_accs),
        "judge_OA": total_judge_ok / total,
        "judge_AA": sum(judge_cat_accs) / len(judge_cat_accs),
        "Token_F1": total_f1 / total,
        "score_counts": score_counts,
        "api_calls": total_api_calls,
        "cache_hits": total_cache_hits,
        "api_errors": total_api_errors,
        "per_category": per_category,
    }


def format_judge_metrics(metrics: dict[str, Any]) -> str:
    """将 Rule vs LLM-Judge 双轨指标格式化为清晰易读的单行摘要。"""
    parts = [
        f"N={metrics['total']}",
        f"OA: {metrics['rule_OA'] * 100:.2f}% -> {metrics['judge_OA'] * 100:.2f}%",
        f"AA: {metrics['rule_AA'] * 100:.2f}% -> {metrics['judge_AA'] * 100:.2f}%",
        f"Token_F1={metrics['Token_F1'] * 100:.2f}%",
    ]
    for cat, stats in metrics["per_category"].items():
        parts.append(
            f"{cat}: {stats['rule_acc'] * 100:.2f}% -> {stats['judge_acc'] * 100:.2f}%"
            f"(N={stats['count']}, partial={stats['partially_correct_count']})"
        )
    parts.append(
        f"API={metrics['api_calls']}/Cache={metrics['cache_hits']}/Err={metrics['api_errors']}"
    )
    return " | ".join(parts)


def run_llm_judge_on_records(
    records: list[dict[str, Any]],
    judge_system_prompt: str,
    target_categories: tuple[str, ...],
    client: Any,
    cache_path: Optional[str] = None,
    max_workers: int = 8,
    logger: Optional[Any] = None,
    log_every: int = 50,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """对预测记录执行“规则短路 + 断点缓存 + 并发 LLM 复核”，返回双轨指标与逐条明细。"""
    assert len(records) > 0, "待裁判的预测记录不能为空"
    assert judge_system_prompt.strip(), "judge_system_prompt 不能为空"
    assert max_workers >= 1, f"max_workers 必须 >= 1，当前为: {max_workers}"

    cache = _load_judge_cache(cache_path)
    judged_records: list[Optional[dict[str, Any]]] = [None] * len(records)
    pending_tasks: list[tuple[int, dict[str, Any], str, str]] = []

    # 第一步：先做零成本规则短路与本地缓存命中，筛出真正需要发 API 的样本
    for idx, rec in enumerate(records):
        sid = str(rec["id"])
        cat = str(rec["category"])
        question = str(rec["question"])
        gt_raw = str(rec["reference"])
        pred_raw = str(rec["prediction"])
        gt_norm = normalize_answer(gt_raw)
        pred_norm = normalize_answer(pred_raw)
        rule_ok = pred_norm == gt_norm

        base_entry = dict(rec)
        base_entry["reference_norm"] = gt_norm
        base_entry["prediction_norm"] = pred_norm
        base_entry["rule_correct"] = rule_ok

        if rule_ok:
            base_entry["judge_score"] = "correct"
            base_entry["judge_correct"] = True
            base_entry["judge_reasoning"] = "Normalized exact match (short-circuited)."
            base_entry["judge_source"] = "exact_match"
            judged_records[idx] = base_entry
            continue

        if not _should_call_judge(cat, target_categories):
            base_entry["judge_score"] = "incorrect"
            base_entry["judge_correct"] = False
            base_entry["judge_reasoning"] = (
                f"Category '{cat}' uses deterministic rule matching only."
            )
            base_entry["judge_source"] = "rule_only"
            judged_records[idx] = base_entry
            continue

        ckey = _make_cache_key(sid, gt_raw, pred_raw)
        if ckey in cache:
            cached = cache[ckey]
            base_entry["judge_score"] = cached["score"]
            base_entry["judge_correct"] = cached["score"] == "correct"
            base_entry["judge_reasoning"] = cached["reasoning"]
            base_entry["judge_source"] = "cache"
            judged_records[idx] = base_entry
            continue

        user_prompt = build_judge_user_prompt(question, gt_raw, gt_norm, pred_raw, pred_norm)
        pending_tasks.append((idx, base_entry, ckey, user_prompt))

    total_pending = len(pending_tasks)
    if logger is not None:
        logger.log(
            f"LLM 裁判任务拆解: 总计 {len(records)} 条 | 缓存命中 {len(records) - total_pending - sum(1 for r in judged_records if r and r['judge_source'] in ('exact_match', 'rule_only'))} 条 | "
            f"本次待请求 API {total_pending} 条 (max_workers={max_workers})"
        )

    # 第二步：仅对未短路且未命中缓存的样本发起 API 请求，并实时追加写入断点缓存
    if total_pending > 0:
        cache_lock = threading.Lock()
        if cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)

        def _judge_one(task: tuple[int, dict[str, Any], str, str]) -> tuple[int, dict[str, Any]]:
            idx, entry, ckey, user_prompt = task
            raw_resp = client.ask(judge_system_prompt, user_prompt)
            parsed = parse_judge_response(raw_resp)

            entry["judge_score"] = parsed["score"]
            entry["judge_correct"] = parsed["score"] == "correct"
            entry["judge_reasoning"] = parsed["reasoning"]
            entry["judge_source"] = "llm_api" if parsed["valid"] else "llm_error"

            # 仅缓存解析成功的裁判结果，网络异常样本不写死缓存，便于重跑自动补齐
            if cache_path and parsed["valid"]:
                cache_line = json.dumps(
                    {
                        "cache_key": ckey,
                        "id": entry["id"],
                        "score": parsed["score"],
                        "reasoning": parsed["reasoning"],
                    },
                    ensure_ascii=False,
                )
                with cache_lock:
                    with open(cache_path, "a", encoding="utf-8") as cf:
                        cf.write(cache_line + "\n")
            return idx, entry

        completed = 0
        if max_workers == 1:
            for task in pending_tasks:
                idx, entry = _judge_one(task)
                judged_records[idx] = entry
                completed += 1
                if logger is not None and (completed % log_every == 0 or completed == total_pending):
                    logger.log(f"LLM 裁判进度: {completed}/{total_pending} 条 API 请求完成")
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_judge_one, task) for task in pending_tasks]
                for fut in as_completed(futures):
                    idx, entry = fut.result()
                    judged_records[idx] = entry
                    completed += 1
                    if logger is not None and (
                        completed % log_every == 0 or completed == total_pending
                    ):
                        logger.log(f"LLM 裁判进度: {completed}/{total_pending} 条 API 请求完成")

    final_records = [rec for rec in judged_records if rec is not None]
    assert len(final_records) == len(records), "裁判汇总后样本数量不一致"

    metrics = compute_judge_metrics(final_records)
    return metrics, final_records
