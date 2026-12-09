"""双卡分布式初始化、NCCL 硬件红线硬校验与跨卡汇总工具。

职责：
    1. 在多卡 DeepSpeed / DDP 训练初始化前强制 `assert` 校验 `NCCL_P2P_DISABLE=1` 与
       `NCCL_IB_DISABLE=1`（适配无 NVLink/P2P 的 8x A40 硬件拓扑，防止通信死锁）；
    2. 提供 `init_distributed`、`seed_everything`、进程信息查询与跨卡指标汇总函数；
    3. 当未初始化分布式进程组时（如单卡 `eval.py`/`infer.py`），查询函数安全返回单进程语义。
输入：
    环境变量（`RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`NCCL_P2P_DISABLE`、`NCCL_IB_DISABLE`）及待汇总张量/对象。
输出：
    返回 `(rank, local_rank, world_size, device)` 或跨卡汇总后的标量/对象列表。
"""

import os
import random
from typing import Any

import numpy as np
import torch
import torch.distributed as dist


def assert_nccl_env() -> None:
    """强校验无 NVLink 8x A40 多卡通信红线，缺失时立即快速失败，严禁静默降级或挂死。"""
    p2p = os.environ.get("NCCL_P2P_DISABLE")
    ib = os.environ.get("NCCL_IB_DISABLE")
    assert p2p == "1", (
        f"多卡训练红线校验失败：必须设置环境变量 NCCL_P2P_DISABLE=1，当前为 {p2p!r}"
    )
    assert ib == "1", (
        f"多卡训练红线校验失败：必须设置环境变量 NCCL_IB_DISABLE=1，当前为 {ib!r}"
    )


def init_distributed(require_nccl_env: bool = True) -> tuple[int, int, int, torch.device]:
    """初始化 DeepSpeed / torch.distributed 进程组，返回 (rank, local_rank, world_size, device)。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        if require_nccl_env:
            assert_nccl_env()
        assert torch.cuda.is_available(), "多卡分布式训练需要可用 CUDA 设备"
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
        return dist.get_rank(), local_rank, dist.get_world_size(), device

    # 单卡调试模式（不初始化 NCCL 进程组）
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size, device


def is_dist_initialized() -> bool:
    """当前进程是否已初始化分布式通信组。"""
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """获取全局进程编号（单卡或未初始化时返回 0）。"""
    return dist.get_rank() if is_dist_initialized() else 0


def get_world_size() -> int:
    """获取总进程数（单卡或未初始化时返回 1）。"""
    return dist.get_world_size() if is_dist_initialized() else 1


def is_main_process() -> bool:
    """判断是否为主进程（Rank 0）。"""
    return get_rank() == 0


def barrier() -> None:
    """跨卡同步路障（单卡时为空操作）。"""
    if is_dist_initialized():
        dist.barrier()


def all_reduce_mean(value: float, device: torch.device) -> float:
    """对标量执行跨卡均值归约（用于汇总训练 loss 等标量指标）。"""
    if not is_dist_initialized():
        return float(value)
    tensor = torch.tensor(float(value), dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= get_world_size()
    return float(tensor.item())


def all_gather_objects(obj: Any) -> list[Any]:
    """跨卡收集任意可序列化 Python 对象（如验证集预测列表）。"""
    if not is_dist_initialized():
        return [obj]
    gathered: list[Any] = [None for _ in range(get_world_size())]
    dist.all_gather_object(gathered, obj)
    return gathered


def seed_everything(seed: int) -> None:
    """统一固定 Python / NumPy / PyTorch 随机种子，保障实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
