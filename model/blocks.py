"""Q-DS-MSConv 基础算子与核心子模块（NODE 1B / NODE 2 / NODE 4A）。

职责：
    将 Q-DS-MSConv V2+ 中边界独立、语义内聚的积木模块抽离至此，方便逐块阅读与维护：
    - `RMSNorm` / `StreamRMSNorm`：单流与 4 路分流无偏置 RMSNorm（FP32 稳定求均值）；
    - `QuestionAttnPool`（NODE 1B）：零初始化问题掩码注意力池化；
    - `OffDiagonalWeaver`（NODE 2）：固定对角为 1 的 4x4 跨层编织 + 深度路由；
    - `ImpulseMSConv`（NODE 4A）：脉冲初始化多尺度深度卷积（1x1 / 3x3 / 5x5 / 7x7）。
输入：
    各子模块按对应节点接收视觉特征张量、问题向量或时空网格信息。
输出：
    输出对应节点的变换后特征张量，全部线性投影与卷积均无偏置项（bias=False）。
"""

import math

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """无偏置单流 RMSNorm，在 FP32 下求均方根以防 BF16 精度下溢。"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [..., dim] -> FP32 求均方根后还原回原精度并按通道缩放
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(x.dtype) * self.weight


class StreamRMSNorm(nn.Module):
    """4 路视觉流各自独立的无偏置 RMSNorm，拉齐原生异构 Merger 的特征范数。"""

    def __init__(self, num_streams: int, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        # [K, 1, dim]：每条视觉流拥有独立缩放参数，直接广播到 [K, N_total, dim]
        self.weight = nn.Parameter(torch.ones(num_streams, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [K, N_total, dim] -> FP32 计算逐 token RMS 后按流缩放
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(x.dtype) * self.weight


class QuestionAttnPool(nn.Module):
    """NODE 1B：零初始化问题掩码注意力池化（Step 0 退化为无偏掩码均值池化）。"""

    def __init__(self, hidden_dim: int = 4096, bottleneck_dim: int = 256, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm_q = RMSNorm(hidden_dim, eps=eps)
        self.w_a = nn.Linear(hidden_dim, 1, bias=False)
        self.w_proj = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
        self.norm_q_out = RMSNorm(bottleneck_dim, eps=eps)

        # w_a 零初始化：避免起步随机打分将注意力锁死在停用词上
        nn.init.zeros_(self.w_a.weight)
        nn.init.normal_(self.w_proj.weight, mean=0.0, std=1.0 / math.sqrt(hidden_dim))

    def forward(
        self,
        e_txt: torch.Tensor,
        q_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """输入问题嵌入 [B, L_q, D] 与掩码 [B, L_q]，输出样本级问题路由向量 q_b: [B, d]。"""
        q_mask_bool = q_mask.to(device=e_txt.device, dtype=torch.bool)
        assert bool((q_mask_bool.sum(dim=-1) > 0).all().item()), "存在有效问题长度为 0 的样本"

        # [B, L_q, 4096] -> 归一化 -> 打分 [B, L_q] -> FP32 掩码 Softmax
        e_n = self.norm_q(e_txt.to(dtype=dtype))
        logits = self.w_a(e_n).squeeze(-1)
        logits_fp32 = logits.float().masked_fill(~q_mask_bool, float("-inf"))
        attn = torch.softmax(logits_fp32, dim=-1).to(dtype)

        # [B, L_q, 1] * [B, L_q, 4096] -> sum(dim=1) -> [B, 4096] -> [B, 256]
        e_bar = torch.sum(attn.unsqueeze(-1) * e_n, dim=1)
        return self.norm_q_out(self.w_proj(e_bar))


class OffDiagonalWeaver(nn.Module):
    """NODE 2：固定对角为 1 的 4x4 跨层非对角编织 + 问题动态深度路由 + 深度位置嵌入。"""

    def __init__(self, num_streams: int = 4, bottleneck_dim: int = 256) -> None:
        super().__init__()
        self.num_streams = num_streams
        self.bottleneck_dim = bottleneck_dim
        self.num_edges = num_streams * (num_streams - 1)  # 4x4 矩阵的 12 条有向非对角边

        self.dA_static = nn.Parameter(torch.zeros(self.num_edges, bottleneck_dim))
        self.w_depth = nn.Linear(bottleneck_dim, self.num_edges, bias=False)
        self.e_k = nn.Parameter(torch.empty(num_streams, 1, bottleneck_dim))

        # 编织增量全零初始化（起步严格等于单位阵 I_4）；深度位置嵌入 e_k ~ N(0, 0.02^2)
        nn.init.zeros_(self.dA_static)
        nn.init.zeros_(self.w_depth.weight)
        nn.init.normal_(self.e_k, mean=0.0, std=0.02)

        # 预注册 12 条非对角边 (dst, src) 坐标与 [1, 4, 4, 1] 单位底板
        off_dst, off_src = [], []
        for dst in range(num_streams):
            for src in range(num_streams):
                if dst != src:
                    off_dst.append(dst)
                    off_src.append(src)
        self.register_buffer("off_diag_dst", torch.tensor(off_dst, dtype=torch.long), persistent=False)
        self.register_buffer("off_diag_src", torch.tensor(off_src, dtype=torch.long), persistent=False)
        self.register_buffer(
            "diag_eye",
            torch.eye(num_streams, dtype=torch.float32).view(1, num_streams, num_streams, 1),
            persistent=False,
        )

    def forward(
        self,
        z0: torch.Tensor,
        q_b: torch.Tensor,
        tok_to_batch: torch.Tensor,
    ) -> torch.Tensor:
        """输入 z0 [4, N_total, d] 与 q_b [B, d]，输出跨层编织后的 z_tilde [4, N_total, d]。"""
        batch_size = q_b.shape[0]
        dtype = z0.dtype

        # [B, 256] -> [B, 12]：动态深度路由增量，限幅在 (-0.5, 0.5)
        dA_dyn = 0.5 * torch.tanh(self.w_depth(q_b))
        # [1, 12, 256] + [B, 12, 1] -> [B, 12, 256]：静态基础边权 + 样本级问题调制
        edge_weights = self.dA_static.unsqueeze(0) + dA_dyn.unsqueeze(-1)

        # 构造批量编织矩阵 A_b: [B, 4_dst, 4_src, 256]，对角恒为 1.0，非对角写入 12 条有向边
        a_b = self.diag_eye.to(dtype=dtype).expand(
            batch_size, self.num_streams, self.num_streams, self.bottleneck_dim
        ).clone()
        a_b[:, self.off_diag_dst, self.off_diag_src, :] = edge_weights

        # [B, 4, 4, 256] -> 按 tok_to_batch 广播为 [N_total, 4, 4, 256]
        a_tok = a_b[tok_to_batch]
        # [N_total, 4_dst, 4_src, 256] x [4_src, N_total, 256] -> [4_dst, N_total, 256] + [4, 1, 256]
        return torch.einsum("nkmd,mnd->knd", a_tok, z0) + self.e_k


class ImpulseMSConv(nn.Module):
    """NODE 4A：脉冲初始化多尺度深度卷积（1x1 恒等切片 + 3/5/7 ReplicationPad2d DWConv）。"""

    def __init__(self, num_streams: int = 4, ffn_dim: int = 512) -> None:
        super().__init__()
        assert ffn_dim % 4 == 0, f"ffn_dim 必须能被 4 个尺度分支整除，收到 {ffn_dim}"
        self.num_streams = num_streams
        self.ffn_dim = ffn_dim
        self.branch_dim = ffn_dim // 4  # 默认 128 通道/尺度

        self.pad3 = nn.ReplicationPad2d(1)
        self.pad5 = nn.ReplicationPad2d(2)
        self.pad7 = nn.ReplicationPad2d(3)
        self.dwconv3 = nn.Conv2d(self.branch_dim, self.branch_dim, kernel_size=3, groups=self.branch_dim, bias=False)
        self.dwconv5 = nn.Conv2d(self.branch_dim, self.branch_dim, kernel_size=5, groups=self.branch_dim, bias=False)
        self.dwconv7 = nn.Conv2d(self.branch_dim, self.branch_dim, kernel_size=7, groups=self.branch_dim, bias=False)

        # 脉冲初始化：核中心为 1 其余为 0，使空间卷积在起步退化为 1x1 点态恒等映射
        for conv, k in ((self.dwconv3, 3), (self.dwconv5, 5), (self.dwconv7, 7)):
            nn.init.zeros_(conv.weight)
            with torch.no_grad():
                conv.weight[:, :, k // 2, k // 2] = 1.0

    def forward(
        self,
        g: torch.Tensor,
        merged_grid_thw: torch.Tensor,
        num_tokens_per_img: torch.Tensor,
    ) -> torch.Tensor:
        """按图切片并折叠时间维 T_m，将 [4, N_total, 512] 执行多尺度 2D 深度卷积后拼回。"""
        # 按每张图 token 数拆分：每项 [4, N_m, 512]
        g_splits = torch.split(g, num_tokens_per_img.tolist(), dim=1)
        out_splits = []

        for g_m, (t_m, h_m, w_m) in zip(g_splits, merged_grid_thw.tolist()):
            t_m, h_m, w_m = int(t_m), int(h_m), int(w_m)
            # [4, T_m*H'_m*W'_m, 512] -> [4, T_m, H'_m, W'_m, 512] -> [4*T_m, 512, H'_m, W'_m]
            g_spatial = (
                g_m.view(self.num_streams, t_m, h_m, w_m, self.ffn_dim)
                .permute(0, 1, 4, 2, 3)
                .reshape(self.num_streams * t_m, self.ffn_dim, h_m, w_m)
            )
            # 切分 4 个 128 通道分支：s0 为零参数 1x1 恒等切片，s1/s2/s3 用边缘复制填充避免黑边伪影
            g0, g1, g2, g3 = torch.split(g_spatial, self.branch_dim, dim=1)
            y_spatial = torch.cat(
                [g0, self.dwconv3(self.pad3(g1)), self.dwconv5(self.pad5(g2)), self.dwconv7(self.pad7(g3))],
                dim=1,
            )
            # [4*T_m, 512, H'_m, W'_m] -> [4, T_m, H'_m, W'_m, 512] -> [4, N_m, 512]
            y_m = (
                y_spatial.view(self.num_streams, t_m, self.ffn_dim, h_m, w_m)
                .permute(0, 1, 3, 4, 2)
                .reshape(self.num_streams, t_m * h_m * w_m, self.ffn_dim)
            )
            out_splits.append(y_m)

        # [4, N_total, 512]：按原打包顺序拼接全部图像
        return torch.cat(out_splits, dim=1)
