"""Adapter 增量权重存取与问题切片提取辅助工具。

职责：
    将 `QDSMSConvInjector` 中无状态的底座定位、问题切片提取与增量权重读写函数抽离至此，
    保持 `injector.py` 聚焦于前向 hook 与上下文管理。
输入：
    底座模型、token 序列与特殊标记 ID、Adapter 实例及权重路径。
输出：
    提供 `get_visual_module`、`extract_question_context`、`save_adapter_weights`、`load_adapter_weights`。
"""

import os

import torch
import torch.nn as nn

from model.q_ds_msconv import QDSMSConv


def get_visual_module(base_model: nn.Module) -> nn.Module:
    """兼容定位 Qwen3-VL 底座中的 visual 子模块，缺失时立即断言报错。"""
    if hasattr(base_model, "visual") and isinstance(base_model.visual, nn.Module):
        return base_model.visual
    if hasattr(base_model, "model") and hasattr(base_model.model, "visual"):
        return base_model.model.visual
    raise AssertionError("无法在底座模型中找到 visual 子模块，请确认加载的是 Qwen3-VL 模型")


@torch.no_grad()
def extract_question_context(
    input_ids: torch.Tensor,
    embed_tokens: nn.Module,
    vision_end_id: int,
    im_end_id: int,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按 (<|vision_end|> .. <|im_end|>) 切片提取问题词向量 E_txt、q_mask 与 img_to_batch。"""
    assert input_ids.ndim == 2, f"input_ids 须为二维 [B, L]，实际为 {tuple(input_ids.shape)}"
    batch_size = input_ids.shape[0]
    embed_device = embed_tokens.weight.device

    q_slices: list[torch.Tensor] = []
    img_to_batch_list: list[int] = []

    for b in range(batch_size):
        ids_b = input_ids[b]
        # 统计本样本包含的全部 <|vision_end|>，支持单样本多图打包
        ve_positions = (ids_b == vision_end_id).nonzero(as_tuple=False).squeeze(-1)
        assert ve_positions.numel() > 0, f"Batch 第 {b} 条样本缺少 <|vision_end|> 标记"
        img_to_batch_list.extend([b] * int(ve_positions.numel()))

        # 取最后一张图结束后的文本段直至本轮 <|im_end|> 作为问题 token 序列
        last_ve = int(ve_positions[-1].item())
        ie_after = (ids_b[last_ve + 1 :] == im_end_id).nonzero(as_tuple=False).squeeze(-1)
        assert ie_after.numel() > 0, f"Batch 第 {b} 条样本在 <|vision_end|> 后缺少 <|im_end|>"
        q_slice = ids_b[last_ve + 1 : last_ve + 1 + int(ie_after[0].item())]
        assert q_slice.numel() > 0, f"Batch 第 {b} 条样本切出的问题序列为空"
        q_slices.append(q_slice)

    # 变长问题右填充为 [B, L_q_max]，并同步构造布尔掩码 q_mask
    max_q_len = max(int(s.numel()) for s in q_slices)
    q_ids = torch.full((batch_size, max_q_len), pad_token_id, dtype=torch.long, device=embed_device)
    q_mask = torch.zeros((batch_size, max_q_len), dtype=torch.bool, device=embed_device)
    for b, s in enumerate(q_slices):
        length = int(s.numel())
        q_ids[b, :length] = s.to(embed_device)
        q_mask[b, :length] = True

    # [B, L_q_max] -> 冻结 embed_tokens -> [B, L_q_max, D]
    e_txt = embed_tokens(q_ids)
    # [M]：每张打包图像对应的样本下标
    img_to_batch = torch.tensor(img_to_batch_list, dtype=torch.long, device=embed_device)
    return e_txt, q_mask, img_to_batch


def save_adapter_weights(adapter: QDSMSConv, save_path: str) -> None:
    """仅保存 Adapter 增量权重与结构元信息（约 19MB），不重复落盘 8B 底座权重。"""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    payload = {
        "arch_config": {
            "hidden_dim": adapter.hidden_dim,
            "bottleneck_dim": adapter.bottleneck_dim,
            "ffn_dim": adapter.ffn_dim,
            "num_streams": adapter.num_streams,
            "use_spatial_gate": adapter.use_spatial_gate,
            "trainable_params": adapter.count_trainable_params(),
        },
        # 统一转 CPU 保存，避免加载时绑定特定 GPU 编号
        "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
    }
    torch.save(payload, save_path)


def load_adapter_weights(adapter: QDSMSConv, ckpt_path: str) -> dict:
    """加载 Adapter 增量权重并强校验结构元信息与严格键匹配。"""
    assert os.path.isfile(ckpt_path), f"Adapter 权重文件不存在: {ckpt_path}"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert isinstance(payload, dict) and "state_dict" in payload and "arch_config" in payload, (
        f"权重文件格式非法（缺少 state_dict 或 arch_config）: {ckpt_path}"
    )

    arch = payload["arch_config"]
    for key in ("hidden_dim", "bottleneck_dim", "ffn_dim", "num_streams", "use_spatial_gate"):
        assert arch[key] == getattr(adapter, key), (
            f"Adapter 架构字段 {key} 不匹配：权重为 {arch[key]}，当前为 {getattr(adapter, key)}"
        )

    adapter.load_state_dict(payload["state_dict"], strict=True)
    return arch
