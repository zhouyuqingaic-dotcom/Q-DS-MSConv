"""全局通用基础配置定义。

职责：
    集中定义模型路径、Q-DS-MSConv 结构超参、通用训练与评测默认配置，
    作为所有领域数据集专属配置（如 SLAKE、VQA-RAD、RSVQA）的基类。
输入：
    实例化时可传入任意字段覆盖默认值。
输出：
    提供 `BaseConfig` 数据类，以及 `get_output_dir()` 与 `to_dict()` 辅助方法。
"""

from dataclasses import asdict, dataclass
import os


@dataclass
class BaseConfig:
    """所有 VQA 领域共享的默认配置基类。"""

    # === 底座模型与精度 ===
    model_path: str = "/home/yuqing/Models/Qwen3-VL-8B-Instruct"
    dtype: str = "bfloat16"

    # === Adapter 类型与 Q-DS-MSConv V2+ 架构超参（与 arch.md 严格一致） ===
    adapter_type: str = "q_ds_msconv"  # 可选："q_ds_msconv"（主方法）或 "lora"（同参数量基线）
    hidden_dim: int = 4096
    bottleneck_dim: int = 256
    ffn_dim: int = 512
    num_streams: int = 4
    use_spatial_gate: bool = False  # False -> 9,878,400 参数；True -> 10,140,544 参数

    # === 同参数量 LLM-LoRA 强基线超参（仅 adapter_type="lora" 时生效） ===
    # 36 层 LLM 注意力层 (q/k/v/o_proj) 在 r=10 下精确 9,584,640（9.58M）可训练参数
    lora_r: int = 10
    lora_alpha: int = 20
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    # === 数据集通用占位（具体领域差异在 config/<dataset>_config.py 中覆盖） ===
    dataset_name: str = ""
    data_root: str = ""
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"
    lang: str = "all"
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 512 * 28 * 28
    system_prompt: str = (
        "You are a helpful visual question answering assistant. "
        "Answer the question concisely based on the image."
    )
    num_workers: int = 4

    # === 双卡 DeepSpeed ZeRO-2 训练超参 ===
    exp_name: str = "v2p_base"
    seed: int = 42
    epochs: int = 5
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    log_every_steps: int = 10
    output_root: str = "outputs"
    log_dir: str = "logs"

    # === 单卡评测与推理生成超参 ===
    max_new_tokens: int = 32
    do_sample: bool = False

    # === LLM-as-a-Judge 领域可配置裁判参数（各数据集可在专属 Config 中覆盖） ===
    # 指定需要送交 LLM 复核的 category 集合；空元组 () 表示所有“规则精确匹配未通过”的样本均送审
    judge_target_categories: tuple[str, ...] = ()
    judge_system_prompt: str = (
        "You are an expert evaluator for visual question answering (VQA). "
        "Evaluate whether the Prediction correctly answers the given Question relative to the Ground Truth.\n"
        "Compare both the Normalized and Raw answers. Use Raw answers when normalization removes "
        "important meaning such as negation, numbers, units, or spatial direction.\n"
        "Criteria:\n"
        "1. \"correct\": Semantically equivalent to Ground Truth and fully answers the Question.\n"
        "2. \"partially_correct\": Captures the core answer but misses secondary required details.\n"
        "3. \"incorrect\": Contradicts Ground Truth, misses the core answer, or answers a different question.\n"
        "Output ONLY one valid JSON object with exactly two keys:\n"
        "{\"reasoning\":\"brief explanation\",\"score\":\"correct|partially_correct|incorrect\"}\n"
        "Do not use markdown fences or any extra text."
    )

    def get_output_dir(self) -> str:
        """返回标准实验产物目录：<output_root>/<dataset>/<exp_name>_seed<seed>。"""
        assert self.dataset_name, "dataset_name 不能为空，请通过 get_config(<dataset>) 获取领域配置"
        return os.path.join(
            self.output_root,
            self.dataset_name,
            f"{self.exp_name}_seed{self.seed}",
        )

    def get_log_dir(self, root_dir: str = "") -> str:
        """返回日志目录路径；若配置为相对路径且传入项目根目录，则自动拼接绝对路径。"""
        assert self.log_dir, "log_dir 不能为空"
        if os.path.isabs(self.log_dir) or not root_dir:
            return self.log_dir
        return os.path.join(root_dir, self.log_dir)

    def to_dict(self) -> dict:
        """序列化为普通字典，便于写入 config.json 快照。"""
        return asdict(self)
