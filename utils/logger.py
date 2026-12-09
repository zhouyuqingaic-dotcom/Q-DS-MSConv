"""实验配置快照、项目级 logs/ 日志与训练过程 CSV 记录工具。

职责：
    1. 提供 `silence_progress_bars()` 关闭 tqdm / HuggingFace 分片加载进度条，
       彻底防止进度条反复刷新 `\r` 冲烂日志文件；
    2. 提供 `build_log_filename()` 生成包含阶段、数据集、语种、实验名、种子与时间戳的规范日志名；
    3. `ExperimentLogger` 同步输出带时间戳文本到控制台、`<output_dir>/run.log` 与项目根目录 `logs/<log_name>`，
       并负责 `config.json` 快照与追加式 CSV 写盘（分布式下仅主进程写盘）。
输入：
    output_dir (str): 实验产物目录；
    enabled (bool): 是否激活写盘与打印（分布式下传 `is_main_process()`）；
    log_dir (str | None): 项目统一日志目录（默认 `"logs"`）；
    log_name (str | None): `logs/` 下的日志文件名（传入则自动双写）。
输出：
    在 `output_dir` 下生成 `config.json`、`run.log` 及 `.csv`/`.json` 文件，
    并在项目根目录 `logs/` 下生成无进度条污染的结构化 `.log` 文件。
"""

import csv
from datetime import datetime
import json
import os
import re
from typing import Any, Optional


def silence_progress_bars() -> None:
    """关闭 tqdm 与 transformers/HF Hub 进度条，避免重定向或后台日志被进度条刷新行淹没。"""
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()


def _sanitize_token(text: str) -> str:
    """清理文件名中的非法分隔字符，保证日志文件名跨平台安全可读。"""
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(text).strip()).strip("_")


def build_log_filename(
    stage: str,
    dataset: str,
    exp_name: str,
    seed: int,
    split: Optional[str] = None,
    lang: Optional[str] = None,
) -> str:
    """生成规范日志文件名：<stage>_<dataset>[_<lang>][_<split>]_<exp_name>_seed<seed>_<YYYYMMDD_HHMMSS>.log。"""
    parts = [_sanitize_token(stage), _sanitize_token(dataset)]
    if lang:
        parts.append(_sanitize_token(lang))
    if split:
        parts.append(_sanitize_token(split))
    parts.append(_sanitize_token(exp_name))
    parts.append(f"seed{seed}")
    parts.append(datetime.now().strftime("%Y%m%d_%H%M%S"))
    return "_".join(parts) + ".log"


class ExperimentLogger:
    """极简实验日志器：config.json 快照 + 追加式 CSV + 控制台/output_dir/logs 三路纯净日志。"""

    def __init__(
        self,
        output_dir: str,
        enabled: bool = True,
        log_dir: Optional[str] = "logs",
        log_name: Optional[str] = None,
    ) -> None:
        self.output_dir = output_dir
        self.enabled = enabled
        self.run_log_file = os.path.join(output_dir, "run.log")
        self.project_log_file: Optional[str] = None

        if self.enabled:
            os.makedirs(self.output_dir, exist_ok=True)
            if log_dir and log_name:
                os.makedirs(log_dir, exist_ok=True)
                self.project_log_file = os.path.join(log_dir, log_name)

    def log(self, message: str) -> None:
        """打印带时间戳消息，并同步追加写入 output_dir/run.log 与 logs/<log_name>。"""
        if not self.enabled:
            return
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {message}"
        print(line, flush=True)
        with open(self.run_log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.project_log_file is not None:
            with open(self.project_log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def save_config(self, cfg: Any, filename: str = "config.json") -> str:
        """将配置对象或字典保存为格式化 JSON 快照。"""
        save_path = os.path.join(self.output_dir, filename)
        if not self.enabled:
            return save_path
        data = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return save_path

    def log_csv(self, row: dict[str, Any], filename: str = "train_log.csv") -> str:
        """向指定 CSV 文件追加一行指标；首次写入时自动生成表头。"""
        csv_path = os.path.join(self.output_dir, filename)
        if not self.enabled:
            return csv_path
        assert len(row) > 0, "写入 CSV 的指标行不能为空"

        file_exists = os.path.isfile(csv_path)
        fieldnames = list(row.keys())
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        return csv_path

    def save_json(self, data: Any, filename: str) -> str:
        """保存任意评测结果或预测详情为 JSON 文件。"""
        save_path = os.path.join(self.output_dir, filename)
        if not self.enabled:
            return save_path
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return save_path
