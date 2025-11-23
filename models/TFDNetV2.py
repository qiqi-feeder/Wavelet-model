import torch
from torch import nn
# 这里沿用你的 Wavelet Encoder
from layers.Wavelet_Enc import WaveletEncoder as Encoder
from layers.RevIN import RevIN


class moving_avg(nn.Module):
    """Moving average block to highlight the trend of time series"""
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x: [B, L, C]
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))  # -> [B, C, L']
        x = x.permute(0, 2, 1)            # -> [B, L', C]
        return x


class series_decomp(nn.Module):
    """Series decomposition block"""
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class Model(nn.Module):
    """
    改动点（相对你 v1）：
    1) 用可学习的、输入相关的 gating 来在多 level 间加权，而不是固定线性层。
    2) gate 是逐变量(channel)的：对每个变量按输入统计量(均值/标准差)生成 level 权重，更细粒度。
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        # 基本设置
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = getattr(configs, 'output_attention', False)
        self.channels = configs.enc_in

        # ---------------------------
        # encoder 列表：每个 wavelet level 一个 encoder
        # 你已有的 v1: configs.wavelet_levels, configs.wavelet, dropout, individual_factor, mode
        # ---------------------------
        assert hasattr(configs, 'wavelet_levels') and len(configs.wavelet_levels) > 0, \
            "Please set configs.wavelet_levels as candidate levels, e.g., [1,2,3,4]"
        self.wavelet_levels = configs.wavelet_levels
        self.num_levels = len(self.wavelet_levels)

        self.encoder_list = nn.ModuleList([
            Encoder(
                enc_in=configs.enc_in,
                seq_len=configs.seq_len,
                level=level,
                wavelet=configs.wavelet,           # 小波基仍由配置给定；后续你要做“自动选择小波基”时可并行多基、再加一层basis gate
                dropout=configs.dropout,
                individual=configs.individual_factor,
                mode=configs.mode
            ) for level in self.wavelet_levels
        ])

        # ---------------------------
        # Level Gating 模块（自动选择 wavelet level）
        # 思路：从输入的逐变量统计量(均值、标准差)生成每个变量、每个 level 的权重
        # 形状：gate_logits: [B, C, num_levels] -> softmax -> [B, C, num_levels]
        # ---------------------------
        gate_hidden = max(16, self.channels // 2)  # 一个小的隐藏维，足够轻量
        # 注意：这里输入特征是 2 (mean & std)，故 Linear(2, gate_hidden)
        self.level_gate = nn.Sequential(
            nn.Linear(2, 32),   # 2 -> 32
            nn.GELU(),
            nn.Linear(32, self.num_levels)  # 32 -> num_levels
        )

        # 预测头保持跟 v1 一致：先做 seq 方向线性映射到 pred_len
        self.dropout = nn.Dropout(p=configs.dropout)
        self.linear1 = nn.Linear(configs.seq_len, configs.pred_len)

        # RevIN & 分解保持一致
        self.decompsition = series_decomp(configs.kernel_size)
        self.revin_layer = RevIN(configs.enc_in, affine=False, subtract_last=False)

    def _build_level_gates(self, x_norm):
        """
        基于输入构造逐变量的 level gates。
        x_norm: [B, L, C] (已做 RevIN(norm))
        返回 gates_flat: [B*C, num_levels]，softmax 后可直接用于加权。
        """
        # 逐变量统计量（均值/标准差），形状 [B, C]
        mu = x_norm.mean(dim=1)            # [B, C]
        sigma = x_norm.std(dim=1) + 1e-6   # [B, C]，防止0
        stats = torch.stack([mu, sigma], dim=-1)  # [B, C, 2]

        # 逐变量生成 gate logits -> [B, C, num_levels]
        gate_logits = self.level_gate(stats)

        # softmax -> 概率（沿 level 维度）
        gates = torch.softmax(gate_logits, dim=-1)  # [B, C, num_levels]

        # 展平成与 encoder 输出一致的 B*C 维度，方便广播
        B, C, _ = gates.shape
        gates_flat = gates.reshape(B * C, self.num_levels)  # [B*C, num_levels]
        return gates_flat  # 待会儿在时间维(L)上做广播

    def forward(self, x_enc):
        """
        x_enc: [B, L, C]
        返回: [B, pred_len, C]
        """
        B, L, C = x_enc.shape

        # RevIN 归一化
        x_norm = self.revin_layer(x_enc, 'norm')

        # 分解
        seasonal_init, trend_init = self.decompsition(x_norm)  # [B,L,C] each

        # 变形为 encoder 所需形状（与你 v1 保持一致）
        # 每个变量独立序列：拼成 B*C 个序列
        trend_bc = trend_init.permute(0, 2, 1).reshape(B * C, L)     # [B*C, L]
        seasonal_bc = seasonal_init.permute(0, 2, 1).reshape(B * C, L)  # [B*C, L]

        # 依次过每个 level 的 encoder，收集输出到第三维（level 维度）
        out_seasonal = torch.zeros((B * C, L, self.num_levels), device=seasonal_bc.device)
        out_trend = torch.zeros((B * C, L, self.num_levels), device=trend_bc.device)

        for idx, encoder in enumerate(self.encoder_list):
            s_out, t_out = encoder(seasonal_bc, trend_bc)   # 期望输出 [B*C, L]
            out_seasonal[:, :, idx] = s_out
            out_trend[:, :, idx] = t_out

        # ---------------------------
        # 自动 level 选择（gating）
        # 构造逐变量 gates: [B*C, num_levels]，在时间维上做广播
        # ---------------------------
        gates_flat = self._build_level_gates(x_norm)  # [B*C, num_levels]
        gates_flat = gates_flat.unsqueeze(1)          # [B*C, 1, num_levels] 以便和 [B*C, L, num_levels] 广播

        # 按 level 加权汇聚（对 num_levels 维求和）
        out_seasonal = (out_seasonal * gates_flat).sum(dim=-1)  # [B*C, L]
        out_trend = (out_trend * gates_flat).sum(dim=-1)        # [B*C, L]

        # 合并 + 线性投到 pred_len
        out = out_seasonal + out_trend                          # [B*C, L]
        out = self.linear1(out)                                  # [B*C, pred_len]
        out = self.dropout(out)

        # 还原回 [B, pred_len, C]
        out = out.view(B, C, self.pred_len).permute(0, 2, 1)

        # RevIN 反变换
        out = self.revin_layer(out, 'denorm')
        return out
