"""Q-DS-MSConv V2+ 主干网络拼装与 1 秒三拍梯度自检（严格对齐 arch.md）。

职责：
    基于 `model/blocks.py` 拼装完整 NODE 0 ~ NODE 5 数据流（含可选 NODE 4S Q-SF 插件），
    并在模块初始化时强制校验精确参数量（9,878,400 / 10,140,544）；
    直接运行本文件（`python -m model.q_ds_msconv`）可执行 1 秒冷启动三拍梯度唤醒自检。
输入：
    x_pool (Tensor): 终层视觉 Merger 特征，shape [N_total, D]；
    ds_list (list[Tensor]): 3 路 DeepStack 视觉特征，各为 [N_total, D]；
    merged_grid_thw (Tensor): 经 2x2 Merger 后的每图网格 (T_m, H'_m, W'_m)，shape [M, 3]；
    e_txt (Tensor): 问题词向量，shape [B, L_q, D]；
    q_mask (Tensor): 问题有效掩码，shape [B, L_q]；
    img_to_batch (Tensor | None): 每张图所属样本下标，shape [M]。
输出：
    tuple[Tensor, list[Tensor]]: 校准后的 (x_pool_out, [x_ds0_out, x_ds1_out, x_ds2_out])。
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.blocks import (
    ImpulseMSConv,
    OffDiagonalWeaver,
    QuestionAttnPool,
    RMSNorm,
    StreamRMSNorm,
)

# arch.md 精确可训练参数量基准（D=4096, d=256, d_ff=512, 4 流, 全无偏置）
EXACT_PARAMS_BASE = 9_878_400
EXACT_PARAMS_QSF = 10_140_544


class QDSMSConv(nn.Module):
    """Q-DS-MSConv V2+ 主网络（9.88M 主干 / 开启 Q-SF 为 10.14M），全算子无偏置。"""

    def __init__(
        self,
        hidden_dim: int = 4096,
        bottleneck_dim: int = 256,
        ffn_dim: int = 512,
        num_streams: int = 4,
        use_spatial_gate: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert num_streams == 4, f"当前仅支持 4 路视觉流（终层 + 3 DeepStack），收到 {num_streams}"
        assert ffn_dim % 4 == 0, f"ffn_dim 必须能被 4 个尺度分支整除，收到 {ffn_dim}"

        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.ffn_dim = ffn_dim
        self.branch_dim = ffn_dim // 4
        self.num_streams = num_streams
        self.use_spatial_gate = use_spatial_gate
        self.eps = eps

        # [1A] 分流降维对齐
        self.norm_in = StreamRMSNorm(num_streams, hidden_dim, eps=eps)
        self.w_down = nn.Parameter(torch.empty(num_streams, hidden_dim, bottleneck_dim))

        # [1B] 零初始化问题注意力池化 & [2] 非对角 4x4 编织
        self.question_pool = QuestionAttnPool(hidden_dim, bottleneck_dim, eps=eps)
        self.weaver = OffDiagonalWeaver(num_streams, bottleneck_dim)

        # [3] 共享 Pre-Norm + Gate/Value 双路投影 & [4A] 脉冲多尺度卷积
        self.norm_mid = RMSNorm(bottleneck_dim, eps=eps)
        self.w_gate = nn.Linear(bottleneck_dim, ffn_dim, bias=False)
        self.w_val = nn.Linear(bottleneck_dim, ffn_dim, bias=False)
        self.msconv = ImpulseMSConv(num_streams, ffn_dim)

        # 尺度路由（4 流 x 4 尺度 = 16）与可选 [4S] Q-SF 空间滤波头
        self.w_scale = nn.Linear(bottleneck_dim, num_streams * 4, bias=False)
        self.w_sp = nn.Linear(bottleneck_dim, num_streams * bottleneck_dim, bias=False) if use_spatial_gate else None

        # [4B] 0.1x 小增益融合投影 & [5] 单图能量锚定零初始化升维
        self.w_fuse = nn.Linear(ffn_dim, bottleneck_dim, bias=False)
        self.norm_out = StreamRMSNorm(num_streams, bottleneck_dim, eps=eps)
        self.w_up = nn.Parameter(torch.zeros(num_streams, bottleneck_dim, hidden_dim))

        self._init_parameters()
        self._assert_exact_param_count()

    def _init_parameters(self) -> None:
        """初始化主干直接持有的权重（子模块内部已在各自 __init__ 中完成冷启动初始化）。"""
        nn.init.normal_(self.w_down, mean=0.0, std=1.0 / math.sqrt(self.hidden_dim))
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=1.0 / math.sqrt(self.bottleneck_dim))
        nn.init.normal_(self.w_val.weight, mean=0.0, std=1.0 / math.sqrt(self.bottleneck_dim))
        nn.init.zeros_(self.w_scale.weight)
        if self.w_sp is not None:
            nn.init.zeros_(self.w_sp.weight)
        # 0.1x 小增益确保起步时 H 由干净的 z_tilde 主导
        nn.init.normal_(self.w_fuse.weight, mean=0.0, std=0.1 / math.sqrt(self.ffn_dim))
        # W_up 置于 RMSNorm_out 之后并零初始化：保障 Step 0 严格零扰动且无除零风险
        nn.init.zeros_(self.w_up)

    def count_trainable_params(self) -> int:
        """统计当前模块内全部可训练参数量。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _assert_exact_param_count(self) -> None:
        """默认维度下强制断言可训练参数量与 arch.md 精确一致。"""
        if (self.hidden_dim, self.bottleneck_dim, self.ffn_dim, self.num_streams) == (4096, 256, 512, 4):
            expected = EXACT_PARAMS_QSF if self.use_spatial_gate else EXACT_PARAMS_BASE
            actual = self.count_trainable_params()
            assert actual == expected, (
                f"参数量与 arch.md 基准不符：实测 {actual:,} != 预期 {expected:,} "
                f"(use_spatial_gate={self.use_spatial_gate})"
            )

    @torch.no_grad()
    def _build_dual_indices(
        self,
        merged_grid_thw: torch.Tensor,
        img_to_batch: Optional[torch.Tensor],
        batch_size: int,
        n_total: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """NODE 0：无梯度构造双索引，解耦图像级能量锚定（tok_to_img）与样本级问题路由（tok_to_batch）。"""
        assert merged_grid_thw.ndim == 2 and merged_grid_thw.shape[1] == 3, (
            f"merged_grid_thw 须为 [M, 3]，实际为 {tuple(merged_grid_thw.shape)}"
        )
        num_imgs = merged_grid_thw.shape[0]
        # [M]：每张图的视觉 token 总数 N_m = T_m * H'_m * W'_m
        num_tokens_per_img = (
            merged_grid_thw[:, 0] * merged_grid_thw[:, 1] * merged_grid_thw[:, 2]
        ).to(device=device, dtype=torch.long)
        assert int(num_tokens_per_img.sum().item()) == n_total, (
            f"网格 token 总数 {int(num_tokens_per_img.sum().item())} != N_total={n_total}"
        )

        # [N_total]：token -> 图像下标 (0..M-1)
        tok_to_img = torch.repeat_interleave(
            torch.arange(num_imgs, device=device, dtype=torch.long), num_tokens_per_img
        )
        if img_to_batch is None:
            assert num_imgs == batch_size, f"缺少 img_to_batch 时须满足 M={num_imgs} == B={batch_size}"
            img_to_batch = torch.arange(batch_size, device=device, dtype=torch.long)
        else:
            img_to_batch = img_to_batch.to(device=device, dtype=torch.long)
            assert img_to_batch.shape == (num_imgs,), f"img_to_batch 形状须为 ({num_imgs},)"

        # [N_total]：token -> 样本下标 (0..B-1)
        return num_tokens_per_img, tok_to_img, img_to_batch[tok_to_img]

    def forward(
        self,
        x_pool: torch.Tensor,
        ds_list: list[torch.Tensor],
        merged_grid_thw: torch.Tensor,
        e_txt: torch.Tensor,
        q_mask: torch.Tensor,
        img_to_batch: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """执行完整 NODE 0 -> NODE 5 前向校准。"""
        assert len(ds_list) == self.num_streams - 1, f"DeepStack 流数须为 {self.num_streams - 1}"
        assert x_pool.ndim == 2 and x_pool.shape[1] == self.hidden_dim, f"x_pool 形状非法: {tuple(x_pool.shape)}"
        assert e_txt.ndim == 3 and e_txt.shape[2] == self.hidden_dim, f"e_txt 形状非法: {tuple(e_txt.shape)}"
        assert q_mask.shape == e_txt.shape[:2], "q_mask 与 e_txt 前两维不匹配"

        # [4, N_total, 4096]：堆叠终层特征与 3 路 DeepStack 特征
        x = torch.stack([x_pool, ds_list[0], ds_list[1], ds_list[2]], dim=0)
        n_total, batch_size, num_imgs = x.shape[1], e_txt.shape[0], merged_grid_thw.shape[0]
        device, dtype = x.device, x.dtype

        # NODE 0：构造双索引
        num_tokens_per_img, tok_to_img, tok_to_batch = self._build_dual_indices(
            merged_grid_thw, img_to_batch, batch_size, n_total, device
        )

        # NODE 1A：[4, N_total, 4096] -> [4, N_total, 256]
        z0 = torch.einsum("knd,kde->kne", self.norm_in(x), self.w_down)

        # NODE 1B：[B, L_q, 4096] -> [B, 256] 问题路由向量
        q_b = self.question_pool(e_txt.to(device=device), q_mask, dtype=dtype)

        # NODE 2：非对角 4x4 跨层编织 + 深度位置嵌入 -> [4, N_total, 256]
        z_tilde = self.weaver(z0, q_b, tok_to_batch)

        # NODE 3 & 4A：共享 Pre-Norm -> Gate/Value 双投影 -> 脉冲多尺度深度卷积
        z_hat = self.norm_mid(z_tilde)  # [4, N_total, 256]
        g_ms = self.msconv(self.w_gate(z_hat), merged_grid_thw, num_tokens_per_img)  # [4, N_total, 512]
        v = self.w_val(z_hat)  # [4, N_total, 512]

        # 尺度路由：[B, 256] -> [B, 4, 4] -> repeat(128) -> [B, 4, 512] -> [4, N_total, 512]
        gamma_b = (1.0 + torch.tanh(self.w_scale(q_b))).view(batch_size, self.num_streams, 4)
        gamma_tok = gamma_b.repeat_interleave(self.branch_dim, dim=-1)[tok_to_batch].permute(1, 0, 2)

        # NODE 4B（含可选 NODE 4S Q-SF）：门控置于 SiLU 之外 + 小增益残差融合
        m_act = gamma_tok * F.silu(g_ms) * v  # [4, N_total, 512]
        if self.w_sp is not None:
            # [B, 4, 256] -> [4, N_total, 256]；缩放内积除以 sqrt(256)=16 稳定幅值
            p_tok = self.w_sp(q_b).view(batch_size, self.num_streams, self.bottleneck_dim)[tok_to_batch].permute(1, 0, 2)
            s_tok = 1.0 + 0.5 * torch.tanh((z_hat * p_tok).sum(dim=-1, keepdim=True) / math.sqrt(self.bottleneck_dim))
            m_act = s_tok * m_act
        h = z_tilde + self.w_fuse(m_act)  # [4, N_total, 256]

        # NODE 5：单图 FP32 stop_grad RMS 锚定 + 零初始化升维残差校准
        with torch.no_grad():
            tok_ms = x.detach().float().pow(2).mean(dim=-1)  # [4, N_total]
            img_ms_sum = torch.zeros((self.num_streams, num_imgs), device=device, dtype=torch.float32)
            img_ms_sum.scatter_add_(1, tok_to_img.unsqueeze(0).expand(self.num_streams, -1), tok_ms)
            sigma_img = torch.sqrt(img_ms_sum / num_tokens_per_img.float().clamp_min(1.0).unsqueeze(0) + self.eps)
            sigma_tok = sigma_img[:, tok_to_img].unsqueeze(-1).to(dtype)  # [4, N_total, 1]

        u = torch.einsum("knd,kde->kne", self.norm_out(h), self.w_up)  # [4, N_total, 4096]
        x_out = x + sigma_tok * u
        return x_out[0], [x_out[1], x_out[2], x_out[3]]


def _run_three_step_self_test(use_spatial_gate: bool) -> None:
    """内置 1 秒级自检：校验精确参数量、Step 0 零扰动与 Step 0->1->2 三拍梯度唤醒。"""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QDSMSConv(use_spatial_gate=use_spatial_gate).to(device)
    expected = EXACT_PARAMS_QSF if use_spatial_gate else EXACT_PARAMS_BASE
    assert model.count_trainable_params() == expected

    # B=2, M=3（样本 0 含两张不同分辨率图，样本 1 含一张图），完整覆盖多图与动态分辨率
    merged_grid_thw = torch.tensor([[1, 4, 4], [1, 6, 4], [1, 4, 6]], dtype=torch.long, device=device)
    img_to_batch = torch.tensor([0, 0, 1], dtype=torch.long, device=device)
    n_total = int((merged_grid_thw[:, 0] * merged_grid_thw[:, 1] * merged_grid_thw[:, 2]).sum().item())

    x_pool = torch.randn(n_total, 4096, device=device)
    ds_list = [torch.randn(n_total, 4096, device=device) for _ in range(3)]
    e_txt = torch.randn(2, 7, 4096, device=device)
    q_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool, device=device)
    target_pool, target_ds = torch.randn_like(x_pool), [torch.randn_like(t) for t in ds_list]

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    node_1b_names = {f"question_pool.{n}" for n, _ in model.question_pool.named_parameters()}

    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        out_pool, out_ds = model(x_pool, ds_list, merged_grid_thw, e_txt, q_mask, img_to_batch)
        if step == 0:
            max_diff = max((out_pool - x_pool).abs().max().item(), *((o - i).abs().max().item() for o, i in zip(out_ds, ds_list)))
            assert max_diff == 0.0, f"Step 0 前向未实现零扰动: max_diff={max_diff}"

        loss = F.mse_loss(out_pool, target_pool) + sum(F.mse_loss(o, t) for o, t in zip(out_ds, target_ds))
        loss.backward()

        grad_max = {}
        for name, param in model.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Step {step}: {name} 梯度异常"
            grad_max[name] = float(param.grad.abs().max().item())

        nonzero = {k for k, v in grad_max.items() if v > 0.0}
        zero = {k for k, v in grad_max.items() if v == 0.0}
        if step == 0:
            assert nonzero == {"w_up"}, f"Step 0 应仅 w_up 获梯，实测: {sorted(nonzero)}"
        elif step == 1:
            assert zero == node_1b_names, f"Step 1 应仅 NODE 1B 零梯，实测: {sorted(zero)}"
        elif step == 2:
            assert len(zero) == 0 and grad_max["question_pool.w_a.weight"] > 0.0, f"Step 2 仍有零梯: {sorted(zero)}"
        optimizer.step()

    tag = "+Q-SF" if use_spatial_gate else "Base"
    print(f"[PASS] Q-DS-MSConv V2+ ({tag}) | params={expected:,} | device={device} | 三拍梯度唤醒通过！")


if __name__ == "__main__":
    _run_three_step_self_test(use_spatial_gate=False)
    _run_three_step_self_test(use_spatial_gate=True)
