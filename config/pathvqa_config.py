"""PathVQA 病理显微影像 VQA 数据集专属配置。

职责：
    收口 PathVQA 的本地 HuggingFace Parquet 路径、划分前缀（`train` / `validation` / `test`）、
    专属训练调度超参、病理图像回答提示词与 DeepSeek OPEN 题临床语义裁判提示词。
输入：
    实例化时可覆盖任意配置字段（如 `epochs=3`、`use_spatial_gate=True`、`seed=2048`）。
输出：
    提供 `PathVQAConfig` 数据类。
"""

from dataclasses import dataclass

from config.base_config import BaseConfig


@dataclass
class PathVQAConfig(BaseConfig):
    """PathVQA 病理显微影像 VQA 默认配置（含完整 train / validation / test 三划分）。"""

    dataset_name: str = "pathvqa"
    data_root: str = "/home/yuqing/Datas/PathVQA_hf"

    # === PathVQA 实验默认命名、随机种子与产物/日志路径（直接改这里即可生效） ===
    exp_name: str = "v2p_base"
    seed: int = 42
    output_root: str = "outputs"       # 实际产物目录：outputs/pathvqa/<exp_name>_seed<seed>/
    log_dir: str = "logs/pathvqa"      # 实际日志目录：logs/pathvqa/<stage>_pathvqa_...log

    # PathVQA_hf/data/ 下的 Parquet 文件前缀：train (19,654) / validation (6,259) / test (6,719)
    train_split: str = "train"
    val_split: str = "validation"
    test_split: str = "test"
    lang: str = "en"

    # === PathVQA 专属双卡训练调度超参 ===
    # 训练集 19,654 条约为 SLAKE-EN 的 4 倍；双卡 global_batch = 2 * 4 * 4 = 32 -> 每 Epoch 约 615 优化步，
    # 3 Epoch 共约 1,845 步，兼顾充分收敛与防过拟合；验证集 6,259 条用 eval_batch_size=16 加速全量验证
    epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05         # 约前 92 步线性预热，平稳完成 Q-DS-MSConv 三拍冷启动
    max_grad_norm: float = 1.0
    log_every_steps: int = 25

    # 病理显微图像分辨率上下限（28 = patch_size 14 * spatial_merge_size 2）
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 512 * 28 * 28

    # 置于 system 角色约束简短准确病理作答，不污染 user 问题段以保护 NODE 1B 问题路由注意力
    system_prompt: str = (
        "Answer the question briefly and directly based on the pathology image. "
        "Use a short medical or pathological term or phrase when possible. "
        "For yes/no questions, answer with yes or no. "
        "Do not add unnecessary explanation."
    )
    # PathVQA 答案词长 p95=6、p99=12、max=34，48 token 足以完整覆盖临床病理短语且控制大集生成耗时
    max_new_tokens: int = 48

    # PathVQA 评测协议：CLOSED (yes/no) 严格规则匹配，OPEN 开放题规则未命中时走 DeepSeek 病理临床语义复核
    judge_target_categories: tuple[str, ...] = ("OPEN",)
    judge_system_prompt: str = (
        "You are an expert evaluator for pathology and medical visual question answering. "
        "Evaluate whether the Prediction correctly answers the given Question relative to the provided Ground Truth.\n\n"
        "Judge only the textual answer equivalence. Do not attempt to reinterpret the pathology image, "
        "replace the Ground Truth, or introduce findings not supported by the provided information.\n\n"
        "Input Usage:\n"
        "* Compare both the Normalized and Raw answers.\n"
        "* Use the normalized answers to ignore harmless formatting and lexical differences.\n"
        "* The raw answers remain authoritative when normalization may have removed or altered medically "
        "meaningful information such as negation, laterality, anatomy, histology, staining, numbers, units, or multiple findings.\n"
        "* Base the required level of specificity on what the Question asks, rather than requiring every detail "
        "appearing in the Ground Truth to be repeated unconditionally.\n\n"
        "Evaluation Criteria:\n\n"
        "1. \"correct\"\n"
        "   The Prediction fully and correctly answers the Question and is clinically and pathologically equivalent to the Ground Truth.\n"
        "   Accept:\n"
        "   * Valid medical/pathological abbreviations and synonyms.\n"
        "   * Equivalent anatomical, histological, or staining terminology.\n"
        "   * Different word order, punctuation, articles, casing, or harmless wrapper phrases.\n"
        "   * Equivalent numerical values expressed using different units.\n"
        "   * Compatible additional specificity that does not contradict the Ground Truth.\n"
        "   * Omission of details that are not required to answer the Question and do not change the medical conclusion.\n\n"
        "2. \"partially_correct\"\n"
        "   The Prediction contains the correct core answer but is incomplete, overly broad, or misses a required non-core attribute.\n"
        "   Use this label when:\n"
        "   * The correct pathology or main finding is identified, but a required location, subtype, grade, "
        "count, or other secondary attribute is omitted.\n"
        "   * The answer is a medically compatible but overly general version of the Ground Truth.\n"
        "   * The answer contains minor extra incorrect information that does not contradict or invalidate the core answer.\n"
        "   Do not use \"partially_correct\" merely because the wording differs from the Ground Truth.\n\n"
        "3. \"incorrect\"\n"
        "   The Prediction fails to provide the correct core answer, directly contradicts the Ground Truth, "
        "answers a different question, or contains an error that changes the medical conclusion.\n"
        "   Judge as \"incorrect\" when:\n"
        "   * A stated laterality, polarity, or benign/malignant status is opposite to the Ground Truth.\n"
        "   * The stated anatomy, histology, pathology, or number is genuinely incompatible with the Ground Truth "
        "and is required by the Question.\n"
        "   * Negation or presence/absence is reversed.\n"
        "   * The answer gives a different core finding.\n"
        "   * Incorrect additional information contradicts or invalidates the otherwise correct finding.\n\n"
        "Important distinctions:\n"
        "* Missing secondary modifier may be \"partially_correct\" when the main finding is correct; "
        "explicitly stating a wrong modifier or opposite status is \"incorrect\".\n"
        "* A broader anatomical/histological description may be \"partially_correct\"; a contradictory one is \"incorrect\".\n"
        "* Numerically equivalent unit conversions are \"correct\". Reasonable rounding may be accepted when exact precision is not required.\n"
        "* A more specific answer is \"correct\" only when the added specificity is compatible with the Ground Truth.\n"
        "* Evaluate the answer at the specificity required by the Question.\n\n"
        "Output Format:\n"
        "Return ONLY one valid JSON object with exactly these two keys:\n"
        "{\"reasoning\":\"brief explanation\",\"score\":\"correct|partially_correct|incorrect\"}\n\n"
        "Do not use markdown fences or include any text outside the JSON object."
    )
