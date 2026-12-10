"""VQA-RAD 医学放射影像 VQA 数据集专属配置。

职责：
    收口 VQA-RAD 的路径、官方测试集文件名（`test_official.jsonl`）、无验证集声明、
    专属训练步长/学习率调度、医学回答提示词与 DeepSeek OPEN 题临床语义裁判配置。
输入：
    实例化时可覆盖任意配置字段（如 `epochs=10`、`use_spatial_gate=True`、`seed=2048`）。
输出：
    提供 `VqaRadConfig` 数据类。
"""

from dataclasses import dataclass

from config.base_config import BaseConfig


@dataclass
class VqaRadConfig(BaseConfig):
    """VQA-RAD 官方划分医学影像 VQA 默认配置（无官方验证集）。"""

    dataset_name: str = "vqa_rad"
    data_root: str = "/home/yuqing/Datas/VQA-RAD"

    # === VQA-RAD 实验默认命名、随机种子与产物/日志路径（直接改这里即可生效） ===
    exp_name: str = "v2p_base"
    seed: int = 42
    output_root: str = "outputs"       # 实际产物目录：outputs/vqa_rad/<exp_name>_seed<seed>/
    log_dir: str = "logs/vqa_rad"      # 实际日志目录：logs/vqa_rad/<stage>_vqa_rad_...log

    # VQA-RAD 仅有 train.jsonl (1,793) 与 test_official.jsonl (451: CLOSED 272 / OPEN 179)，无官方验证集
    train_split: str = "train"
    val_split: str = ""                # 空字符串显式标识“无验证集”
    test_split: str = "test_official"
    lang: str = "en"                   # VQA-RAD 为纯英文放射影像数据集

    # === VQA-RAD 专属双卡训练调度超参 ===
    # 训练集 1,793 条约为 SLAKE-EN 的 1/2.7；双卡 global_batch = 2 * 4 * 2 = 16 -> 每 Epoch 约 113 步，
    # 8 Epoch 共约 904 优化步（与 SLAKE 770 步同一优化预算量级），双卡 A40 全程约 30 分钟
    epochs: int = 6 #8
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06         # 约前 54 步线性预热，保证 Q-DS-MSConv 三拍冷启动平稳唤醒
    max_grad_norm: float = 1.0
    log_every_steps: int = 10

    # 医学影像分辨率上下限（28 = patch_size 14 * spatial_merge_size 2）
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 512 * 28 * 28

    # 简洁强约束医学提示词（放在 system 角色不污染 user 侧问题路由 token）
    system_prompt: str = (
        "Answer the question briefly and directly based on the image. "
        "Use a short medical term or phrase when possible. "
        "For yes/no questions, answer with yes or no. "
        "Do not add unnecessary explanation."
    )
    # VQA-RAD 最长标准答案 17 词，48 token 足以完整容纳临床描述短语
    max_new_tokens: int = 48

    # VQA-RAD 评测协议：CLOSED (272) 严格规则匹配，OPEN (179) 规则未命中时走 DeepSeek 临床语义复核
    judge_target_categories: tuple[str, ...] = ("OPEN",)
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
