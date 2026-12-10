"""同参数量 LoRA 强基线非侵入式挂载器（领域无关）。

职责：
    面向 Qwen3-VL-8B 冻结底座提供与 `QDSMSConvInjector` 完全一致的鸭子类型接口，
    复用全套双卡 DeepSpeed ZeRO-2 训练、单卡评测、同屏对比与 DeepSeek 裁判链路：
    1. 冻结底座全部权重，并通过 `peft.inject_adapter_in_model` 原地注入 LoRA（默认 LLM 注意力层
       `q_proj/k_proj/v_proj/o_proj`, `r=10, alpha=20`，精确 9,584,640 可训练参数）；
    2. 提供 `trainable_parameters` / `count_trainable_params` / `set_train_mode` / `set_eval_mode`
       / `bind_question`（空操作）/ `disable`（关闭 LoRA 对照基线）；
    3. 仅落盘与加载约 19MB 的 LoRA 增量权重与结构元信息，支持评测/推理自动识别。
输入：
    base_model: 已加载的 `Qwen3VLForConditionalGeneration` 模型；
    lora_r / lora_alpha / lora_dropout / target_modules 或 `BaseConfig` 实例（经 `from_config`）。
输出：
    提供 `LoraInjector` 管理器类。
"""

from contextlib import contextmanager
import os
from typing import Iterator

import torch
import torch.nn as nn


class LoraInjector:
    """面向 Qwen3-VL-8B 的原地 LoRA 挂载器（与 QDSMSConvInjector 接口完全对齐）。"""

    def __init__(
        self,
        base_model: nn.Module,
        lora_r: int = 10,
        lora_alpha: int = 20,
        lora_dropout: float = 0.05,
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    ) -> None:
        from peft import LoraConfig, inject_adapter_in_model
        from peft.tuners.tuners_utils import BaseTunerLayer

        assert lora_r >= 1, f"lora_r 必须 >= 1，当前为 {lora_r}"
        assert lora_alpha >= 1, f"lora_alpha 必须 >= 1，当前为 {lora_alpha}"
        assert len(target_modules) > 0, "target_modules 不能为空"

        self.base_model = base_model
        self.lora_r = int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.target_modules = tuple(target_modules)

        # 1. 先冻结 8B 底座全部参数，杜绝意外解冻视觉或语言主干
        for param in self.base_model.parameters():
            param.requires_grad = False

        ref_param = next(self.base_model.parameters())
        ref_device, ref_dtype = ref_param.device, ref_param.dtype

        # 2. 原地注入 LoRA（不套 PeftModel 外壳，确保 DeepSpeed 与 model.generate 行为零差异）
        lora_cfg = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=list(self.target_modules),
            bias="none",
        )
        inject_adapter_in_model(lora_cfg, self.base_model)

        # 3. 将新注入的 LoRA 分支对齐到底座设备与精度（与 QDSMSConv BF16 ZeRO-2 严格一致）
        self._tuner_layers: list[BaseTunerLayer] = []
        for module in self.base_model.modules():
            if isinstance(module, BaseTunerLayer):
                self._tuner_layers.append(module)
                if hasattr(module, "lora_A"):
                    module.lora_A.to(device=ref_device, dtype=ref_dtype)
                if hasattr(module, "lora_B"):
                    module.lora_B.to(device=ref_device, dtype=ref_dtype)

        assert len(self._tuner_layers) > 0, (
            f"未在底座模型中匹配到任何 LoRA 目标层: {self.target_modules}"
        )

        # 4. 强校验全模型仅 LoRA 参数可训练，杜绝底座权重泄露梯度
        self._lora_param_names: list[str] = []
        self._lora_params: list[nn.Parameter] = []
        for name, param in self.base_model.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
                self._lora_param_names.append(name)
                self._lora_params.append(param)
            else:
                param.requires_grad = False

        self._trainable_params_count = sum(p.numel() for p in self._lora_params)
        total_trainable = sum(p.numel() for p in self.base_model.parameters() if p.requires_grad)
        assert self._trainable_params_count > 0, "LoRA 可训练参数量异常为 0"
        assert total_trainable == self._trainable_params_count, (
            f"可训练参数泄露：全模型 {total_trainable:,} != LoRA {self._trainable_params_count:,}"
        )

    @classmethod
    def from_config(cls, base_model: nn.Module, tokenizer, cfg) -> "LoraInjector":
        """直接从 BaseConfig 构建并挂载 LoraInjector（tokenizer 参数仅用于保持与 QDSMSConvInjector 签名一致）。"""
        del tokenizer
        return cls(
            base_model=base_model,
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=tuple(cfg.lora_target_modules),
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        """返回仅属于 LoRA 分支的可训练参数列表，供优化器或 DeepSpeed 使用。"""
        return list(self._lora_params)

    def count_trainable_params(self) -> int:
        """返回精确的 LoRA 可训练参数总量。"""
        return self._trainable_params_count

    def set_train_mode(self) -> None:
        """底座保持 eval 避免随机性，仅开启 LoRA 层的 dropout 训练态。"""
        self.base_model.eval()
        for layer in self._tuner_layers:
            if hasattr(layer, "lora_dropout"):
                layer.lora_dropout.train()

    def set_eval_mode(self) -> None:
        """底座与 LoRA 层均切至 eval 模式。"""
        self.base_model.eval()

    @contextmanager
    def bind_question(self, input_ids: torch.Tensor) -> Iterator[None]:
        """与 QDSMSConvInjector 保持统一接口（LoRA 无需视觉出口问题上下文绑定）。"""
        del input_ids
        yield

    @contextmanager
    def disable(self) -> Iterator[None]:
        """临时关闭所有 LoRA 旁路，用于 infer.py 在同一份 8B 权重上同屏对比 Base vs LoRA。"""
        for layer in self._tuner_layers:
            layer.enable_adapters(False)
        try:
            yield
        finally:
            for layer in self._tuner_layers:
                layer.enable_adapters(True)

    def save_adapter(self, save_path: str) -> None:
        """仅保存 LoRA 增量权重与结构元信息（约 19MB），不重复落盘 8B 底座权重。"""
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        lora_state = {
            name: param.detach().cpu()
            for name, param in self.base_model.named_parameters()
            if "lora_" in name
        }
        assert len(lora_state) == len(self._lora_param_names), "LoRA 状态字典键数异常"
        payload = {
            "arch_config": {
                "adapter_type": "lora",
                "lora_r": self.lora_r,
                "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "lora_target_modules": list(self.target_modules),
                "trainable_params": self._trainable_params_count,
                "use_spatial_gate": False,
            },
            "state_dict": lora_state,
        }
        torch.save(payload, save_path)

    def load_adapter(self, ckpt_path: str) -> dict:
        """加载 LoRA 增量权重并强校验结构元信息与逐键精确匹配。"""
        assert os.path.isfile(ckpt_path), f"LoRA 权重文件不存在: {ckpt_path}"
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert isinstance(payload, dict) and "state_dict" in payload and "arch_config" in payload, (
            f"权重文件格式非法（缺少 state_dict 或 arch_config）: {ckpt_path}"
        )

        arch = payload["arch_config"]
        assert arch.get("adapter_type") == "lora", f"权重类型不是 lora: {arch.get('adapter_type')}"
        assert int(arch["lora_r"]) == self.lora_r, (
            f"lora_r 不匹配：权重为 {arch['lora_r']}，当前为 {self.lora_r}"
        )
        assert int(arch["lora_alpha"]) == self.lora_alpha, (
            f"lora_alpha 不匹配：权重为 {arch['lora_alpha']}，当前为 {self.lora_alpha}"
        )
        assert tuple(arch["lora_target_modules"]) == self.target_modules, (
            f"lora_target_modules 不匹配：权重为 {arch['lora_target_modules']}，当前为 {self.target_modules}"
        )

        state_dict = payload["state_dict"]
        param_map = dict(self.base_model.named_parameters())
        expected_keys = set(self._lora_param_names)
        loaded_keys = set(state_dict.keys())
        assert expected_keys == loaded_keys, (
            f"LoRA 权重键集合不匹配：缺失 {len(expected_keys - loaded_keys)}，多余 {len(loaded_keys - expected_keys)}"
        )

        with torch.no_grad():
            for name in self._lora_param_names:
                target = param_map[name]
                src = state_dict[name]
                assert tuple(target.shape) == tuple(src.shape), (
                    f"LoRA 参数 {name} 形状不匹配：{tuple(src.shape)} vs {tuple(target.shape)}"
                )
                target.copy_(src.to(device=target.device, dtype=target.dtype))
        return arch
