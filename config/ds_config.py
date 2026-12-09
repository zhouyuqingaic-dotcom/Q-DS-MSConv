"""DeepSpeed 双卡 ZeRO-2 与 Cosine 学习率调度配置生成器。

职责：
    根据全局配置对象与总训练步数，动态组装 DeepSpeed ZeRO-2 + BF16 + AdamW + WarmupCosineLR 配置字典。
输入：
    cfg (BaseConfig): 实验配置对象；
    total_training_steps (int): 总优化器更新步数；
    world_size (int): 参与训练的 GPU 卡数（默认双卡 2）。
输出：
    dict: 可直接传给 `deepspeed.initialize(config=...)` 的配置字典。
"""

from config.base_config import BaseConfig


def build_ds_config(
    cfg: BaseConfig,
    total_training_steps: int,
    world_size: int = 2,
) -> dict:
    """生成 DeepSpeed ZeRO-2 + WarmupCosineLR 配置字典。"""
    assert total_training_steps > 0, f"total_training_steps 必须大于 0，当前为 {total_training_steps}"
    assert world_size >= 1, f"world_size 必须 >= 1，当前为 {world_size}"
    assert cfg.per_device_train_batch_size > 0, "per_device_train_batch_size 必须大于 0"
    assert cfg.gradient_accumulation_steps > 0, "gradient_accumulation_steps 必须大于 0"

    warmup_steps = max(1, int(total_training_steps * cfg.warmup_ratio))
    train_batch_size = (
        cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps * world_size
    )

    use_bf16 = cfg.dtype == "bfloat16"
    use_fp16 = cfg.dtype == "float16"
    assert use_bf16 or use_fp16, f"DeepSpeed 混合精度仅支持 bfloat16/float16，当前为 {cfg.dtype}"

    return {
        "train_batch_size": train_batch_size,
        "train_micro_batch_size_per_gpu": cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "gradient_clipping": cfg.max_grad_norm,
        "steps_per_print": 10**9,  # 交由 utils/logger.py 统一打印，避免刷屏
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": cfg.learning_rate,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": cfg.weight_decay,
                # 使用 PyTorch 原生 AdamW，避免在无 ninja 环境下触发 fused_adam C++ JIT 编译失败
                "torch_adam": True,
                "adam_w_mode": True,
            },
        },
        "scheduler": {
            "type": "WarmupCosineLR",
            "params": {
                "total_num_steps": total_training_steps,
                "warmup_num_steps": warmup_steps,
                "warmup_min_ratio": 0.0,
                "cos_min_ratio": 0.05,
                "warmup_type": "linear",
            },
        },
        "bf16": {"enabled": use_bf16},
        "fp16": {"enabled": use_fp16},
        "zero_optimization": {
            "stage": 2,
            "allgather_partitions": True,
            "allgather_bucket_size": 2e8,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 2e8,
            "contiguous_gradients": True,
        },
        "wall_clock_breakdown": False,
    }
