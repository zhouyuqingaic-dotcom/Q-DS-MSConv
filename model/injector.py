"""Q-DS-MSConv 非侵入式底座挂载器。

职责：
    在不修改 transformers 源码的前提下，冻结 Qwen3-VL-8B 底座并挂载 `QDSMSConv`：
    1. 通过 `bind_question(input_ids)` 绑定当前批次问题上下文；
    2. 通过 forward hook 拦截 `model.visual` 出口并执行在线 4 路视觉特征校准；
    3. 提供 `disable()` 基线对照开关及 `save_adapter` / `load_adapter` 增量存取入口。
输入：
    base_model: 已加载的 `Qwen3VLForConditionalGeneration` 模型；
    tokenizer: 对应分词器；
    架构维度参数或 `BaseConfig` 实例（经 `from_config`）。
输出：
    提供 `QDSMSConvInjector` 管理器类。
"""

from contextlib import contextmanager
from typing import Iterator, Optional

import torch
import torch.nn as nn

from model.adapter_io import (
    extract_question_context,
    get_visual_module,
    load_adapter_weights,
    save_adapter_weights,
)
from model.q_ds_msconv import QDSMSConv


class QDSMSConvInjector:
    """面向 Qwen3-VL-8B 的非侵入式 Q-DS-MSConv 挂载与问题上下文管理器。"""

    def __init__(
        self,
        base_model: nn.Module,
        tokenizer,
        hidden_dim: int = 4096,
        bottleneck_dim: int = 256,
        ffn_dim: int = 512,
        num_streams: int = 4,
        use_spatial_gate: bool = False,
    ) -> None:
        self.base_model = base_model
        self.visual = get_visual_module(base_model)
        self.embed_tokens = base_model.get_input_embeddings()
        assert self.embed_tokens is not None, "底座模型缺少 input_embeddings（embed_tokens）"
        assert hasattr(self.visual, "spatial_merge_size"), "visual 子模块缺少 spatial_merge_size 属性"
        self.spatial_merge_size = int(self.visual.spatial_merge_size)
        assert self.spatial_merge_size >= 1, f"非法 spatial_merge_size={self.spatial_merge_size}"

        # 读取对话模板边界标记 ID，供 bind_question 精准切片问题段
        self.vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        self.im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.pad_token_id = tokenizer.pad_token_id
        assert isinstance(self.vision_end_id, int) and self.vision_end_id >= 0, "未识别 <|vision_end|>"
        assert isinstance(self.im_end_id, int) and self.im_end_id >= 0, "未识别 <|im_end|>"
        assert isinstance(self.pad_token_id, int) and self.pad_token_id >= 0, "pad_token_id 非法"

        # 冻结 8B 底座全部参数，仅挂载并开放 Q-DS-MSConv 可训练参数
        for param in self.base_model.parameters():
            param.requires_grad = False

        ref_param = next(self.visual.parameters())
        self.adapter = QDSMSConv(
            hidden_dim=hidden_dim,
            bottleneck_dim=bottleneck_dim,
            ffn_dim=ffn_dim,
            num_streams=num_streams,
            use_spatial_gate=use_spatial_gate,
        ).to(device=ref_param.device, dtype=ref_param.dtype)
        self.base_model.q_ds_msconv = self.adapter

        # 强校验全模型只有 Adapter 参数可训练，杜绝底座意外解冻
        total_trainable = sum(p.numel() for p in self.base_model.parameters() if p.requires_grad)
        assert total_trainable == self.adapter.count_trainable_params(), (
            f"可训练参数泄露：全模型 {total_trainable:,} != Adapter {self.adapter.count_trainable_params():,}"
        )

        self.enabled: bool = True
        self._context: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._hook_handle = self.visual.register_forward_hook(self._visual_post_hook, with_kwargs=True)

    @classmethod
    def from_config(cls, base_model: nn.Module, tokenizer, cfg) -> "QDSMSConvInjector":
        """直接从 BaseConfig 构建并挂载 QDSMSConvInjector。"""
        return cls(
            base_model=base_model,
            tokenizer=tokenizer,
            hidden_dim=cfg.hidden_dim,
            bottleneck_dim=cfg.bottleneck_dim,
            ffn_dim=cfg.ffn_dim,
            num_streams=cfg.num_streams,
            use_spatial_gate=cfg.use_spatial_gate,
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        """返回仅属于 Adapter 的可训练参数列表，供优化器或 DeepSpeed 使用。"""
        return [p for p in self.adapter.parameters() if p.requires_grad]

    def count_trainable_params(self) -> int:
        """返回精确的 Adapter 可训练参数总量。"""
        return self.adapter.count_trainable_params()

    def set_train_mode(self) -> None:
        """底座保持 eval 避免随机性，仅 Adapter 切至 train 模式。"""
        self.base_model.eval()
        self.adapter.train()

    def set_eval_mode(self) -> None:
        """底座与 Adapter 均切至 eval 模式。"""
        self.base_model.eval()
        self.adapter.eval()

    def remove(self) -> None:
        """卸载 forward hook，恢复纯净底座。"""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    @contextmanager
    def disable(self) -> Iterator[None]:
        """临时跳过 Adapter 校准，用于 infer.py 在同一份 8B 权重上同屏对比 Base vs Adapter。"""
        prev = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = prev

    @contextmanager
    def bind_question(self, input_ids: torch.Tensor) -> Iterator[None]:
        """在一次前向或 generate 期间绑定当前批次的问题上下文，退出时强制清空防跨 batch 泄漏。"""
        assert self._context is None, "禁止嵌套调用 bind_question，避免上下文相互覆盖"
        self._context = extract_question_context(
            input_ids=input_ids,
            embed_tokens=self.embed_tokens,
            vision_end_id=self.vision_end_id,
            im_end_id=self.im_end_id,
            pad_token_id=self.pad_token_id,
        )
        try:
            yield
        finally:
            self._context = None

    def _visual_post_hook(
        self,
        module: nn.Module,
        args: tuple,
        kwargs: dict,
        output: tuple[torch.Tensor, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """拦截 visual.forward 出口，将 Merger 前 grid_thw 换算为 Merger 后网格并执行校准。"""
        if not self.enabled:
            return output

        assert self._context is not None, (
            "调用含图前向前必须先通过 `with injector.bind_question(input_ids):` 绑定问题"
        )
        assert isinstance(output, tuple) and len(output) == 2, f"visual 输出格式异常: {type(output)}"
        x_pool, ds_list = output

        grid_thw = kwargs.get("grid_thw", args[1] if len(args) >= 2 else None)
        assert grid_thw is not None and grid_thw.ndim == 2 and grid_thw.shape[1] == 3, "无法获取合法 grid_thw"

        # visual.forward 接收的是 2x2 Merger 之前的 patch 网格，需除以 spatial_merge_size 换算
        s = self.spatial_merge_size
        assert bool(((grid_thw[:, 1] % s == 0) & (grid_thw[:, 2] % s == 0)).all().item()), (
            f"grid_thw 不能被 spatial_merge_size={s} 整除"
        )
        merged_grid_thw = torch.stack([grid_thw[:, 0], grid_thw[:, 1] // s, grid_thw[:, 2] // s], dim=-1)  # [M, 3]

        e_txt, q_mask, img_to_batch = self._context
        return self.adapter(x_pool, ds_list, merged_grid_thw, e_txt, q_mask, img_to_batch)

    def save_adapter(self, save_path: str) -> None:
        """仅保存 Adapter 增量权重。"""
        save_adapter_weights(self.adapter, save_path)

    def load_adapter(self, ckpt_path: str) -> dict:
        """加载并校验 Adapter 增量权重。"""
        return load_adapter_weights(self.adapter, ckpt_path)
