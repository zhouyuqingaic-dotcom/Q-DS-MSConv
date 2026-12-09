"""SLAKE 医学 VQA 数据集专属配置。

职责：
    收口 SLAKE 的路径、划分文件名（注意验证集为 validate.json）、语种过滤开关、
    图像分辨率范围与系统提示词；后续新增 VQA-RAD / RSVQA 时直接复制本文件扩展。
输入：
    实例化时可覆盖任意配置字段（如 lang="zh"、use_spatial_gate=True）。
输出：
    提供 `SlakeConfig` 数据类。
"""

from dataclasses import dataclass

from config.base_config import BaseConfig


@dataclass
class SlakeConfig(BaseConfig):
    """SLAKE 1.0 医学影像 VQA 默认配置。"""

    dataset_name: str = "slake"
    data_root: str = "/home/yuqing/Datas/SLAKE/Slake1.0"

    # === SLAKE 实验默认命名、随机种子与产物/日志路径（直接改这里即可生效，无需每次传 CLI 参数） ===
    exp_name: str = "v2p_base"
    seed: int = 42
    output_root: str = "outputs"     # 实际产物目录：outputs/slake/<exp_name>_seed<seed>/
    log_dir: str = "logs/slake"      # 实际日志目录：logs/slake/<stage>_slake_...log

    # SLAKE 真实目录内验证集文件名为 validate.json（非 val.json）
    train_split: str = "train"
    val_split: str = "validate"
    test_split: str = "test"

    # 语种开关：
    # - "en"（推荐主基准）：SLAKE-EN（train 4,918 / val 1,053 / test 1,061），与 LLaVA-Med / BiomedGPT 等顶会论文直接对齐；
    # - "zh"：仅中文；"all"：中英双语（注意：若切换为 "all"，请同步将下方 system_prompt 改为兼容中文 "是/否" 的版本）
    lang: str = "en"

    # === SLAKE 专属双卡训练调度超参（不同数据集样本量差异大，各数据集在各自 *_config.py 独立调优） ===
    # SLAKE-EN 有效训练集 4,918 条；双卡 global_batch = 2 * 4 * 4 = 32 -> 每 Epoch 约 154 优化步，5 Epoch 共约 770 步
    epochs: int = 5
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05       # 约前 39 步线性预热，配合 Q-DS-MSConv 三拍零扰动冷启动平稳唤醒
    max_grad_norm: float = 1.0
    log_every_steps: int = 10

    # 医学影像分辨率上下限（28 = patch_size 14 * spatial_merge_size 2）
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 512 * 28 * 28

    # 置于 system 角色中约束回答格式：既能抑制模型啰嗦输出，又不污染 user 问题段（保证 NODE 1B 聚焦真实医学提问词）
    system_prompt: str = (
        "Answer the question briefly and directly based on the image. "
        "Use a short medical term or phrase when possible. "
        "For yes/no questions, answer with yes or no. "
        "Do not add unnecessary explanation."
    )
    max_new_tokens: int = 32

    # SLAKE 评测协议：CLOSED 题走严格规则匹配，仅对规则未命中的 OPEN 开放题调用 DeepSeek 临床语义复核
    judge_target_categories: tuple[str, ...] = ("OPEN",)
    # 沿用 MedVQA-CMDA-SSM 临床等价三档裁判标准（correct / partially_correct / incorrect），便于跨项目横向对齐
    judge_system_prompt: str = (
        "You are an expert evaluator for medical visual question answering. "
        "Evaluate whether the Prediction correctly answers the given Question relative to the provided Ground Truth.\n\n"
        "Judge only the textual answer equivalence. Do not attempt to reinterpret the medical image, "
        "replace the Ground Truth, or introduce findings not supported by the provided information.\n\n"
        "Input Usage:\n"
        "* Compare both the Normalized and Raw answers.\n"
        "* Use the normalized answers to ignore harmless formatting and lexical differences.\n"
        "* The raw answers remain authoritative when normalization may have removed or altered medically "
        "meaningful information such as negation, laterality, anatomy, numbers, units, or multiple findings.\n"
        "* Base the required level of specificity on what the Question asks, rather than requiring every detail "
        "appearing in the Ground Truth to be repeated unconditionally.\n\n"
        "Evaluation Criteria:\n\n"
        "1. \"correct\"\n"
        "   The Prediction fully and correctly answers the Question and is clinically equivalent to the Ground Truth.\n"
        "   Accept:\n"
        "   * Valid medical abbreviations and synonyms.\n"
        "   * Equivalent anatomical or modality terminology.\n"
        "   * Different word order, punctuation, articles, casing, or harmless wrapper phrases.\n"
        "   * Equivalent numerical values expressed using different units.\n"
        "   * Compatible additional specificity that does not contradict the Ground Truth.\n"
        "   * Omission of details that are not required to answer the Question and do not change the medical conclusion.\n\n"
        "2. \"partially_correct\"\n"
        "   The Prediction contains the correct core answer but is incomplete, overly broad, or misses a required non-core attribute.\n"
        "   Use this label when:\n"
        "   * The correct pathology or main finding is identified, but a required location, laterality, severity, "
        "count, or other secondary attribute is omitted.\n"
        "   * The answer is a medically compatible but overly general version of the Ground Truth.\n"
        "   * The answer contains minor extra incorrect information that does not contradict or invalidate the core answer.\n"
        "   Do not use \"partially_correct\" merely because the wording differs from the Ground Truth.\n\n"
        "3. \"incorrect\"\n"
        "   The Prediction fails to provide the correct core answer, directly contradicts the Ground Truth, "
        "answers a different question, or contains an error that changes the medical conclusion.\n"
        "   Judge as \"incorrect\" when:\n"
        "   * A stated laterality is opposite to the Ground Truth.\n"
        "   * The stated anatomy, modality, pathology, or number is genuinely incompatible with the Ground Truth "
        "and is required by the Question.\n"
        "   * Negation or presence/absence is reversed.\n"
        "   * The answer gives a different core finding.\n"
        "   * Incorrect additional information contradicts or invalidates the otherwise correct finding.\n\n"
        "Important distinctions:\n"
        "* Missing laterality may be \"partially_correct\" when the main finding is correct; "
        "explicitly stating the wrong laterality is \"incorrect\".\n"
        "* A broader anatomical description may be \"partially_correct\"; a contradictory anatomical location is \"incorrect\".\n"
        "* Numerically equivalent unit conversions are \"correct\". Reasonable rounding may be accepted when exact precision is not required.\n"
        "* A more specific answer is \"correct\" only when the added specificity is compatible with the Ground Truth.\n"
        "* Evaluate the answer at the specificity required by the Question.\n\n"
        "Output Format:\n"
        "Return ONLY one valid JSON object with exactly these two keys:\n"
        "{\"reasoning\":\"brief explanation\",\"score\":\"correct|partially_correct|incorrect\"}\n\n"
        "Do not use markdown fences or include any text outside the JSON object."
    )
