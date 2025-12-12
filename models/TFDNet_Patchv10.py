import torch
from torch import nn
from layers.Wavelet_Enc import WaveletEncoder as Encoder
from layers.RevIN import RevIN
import torch.nn.functional as F


# -------------------- helpers --------------------
class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x: [B, L, C]
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        mean = self.moving_avg(x)
        res = x - mean
        return res, mean


# -------------------- cross-(basis×level) attention --------------------
class CrossLevelBlock(nn.Module):
    """Attention across (basis×level) grid; keeps time axis intact.
    Input:  [B*C, L, Bn, Ln] → tokens [B*C, Bn*Ln, L] (embed=L)
    Output: [B*C, L, Bn, Ln]
    """
    def __init__(self, seq_len: int, num_heads: int = 4, dropout: float = 0.1, ffn_expansion: int = 2):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=seq_len,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(seq_len)
        self.ffn = nn.Sequential(
            nn.Linear(seq_len, seq_len * ffn_expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(seq_len * ffn_expansion, seq_len)
        )
        self.ln2 = nn.LayerNorm(seq_len)

    def forward(self, x_bl):
        Bc, L, Bn, Ln = x_bl.shape
        # [B*C, Bn*Ln, L]
        tokens = x_bl.permute(0, 2, 3, 1).contiguous().view(Bc, Bn * Ln, L)
        attn_out, _ = self.mha(tokens, tokens, tokens)
        tokens = self.ln1(tokens + self.dropout(attn_out))
        ffn_out = self.ffn(tokens)
        tokens = self.ln2(tokens + self.dropout(ffn_out))
        x_bl = tokens.view(Bc, Bn, Ln, L).permute(0, 3, 1, 2).contiguous()
        return x_bl


# -------------------- Patch-MLP Head (替换原来的 Transformer PatchHead) --------------------
class PatchHead(nn.Module):
    """Time-axis patching head for seasonal branch.
    Input:  [B*C, L]
    Output: [B*C, pred_len]
    """
    def __init__(self, pred_len: int, patch_len: int = 16, stride: int = 8,
                 d_model: int = 128, n_heads: int = 4, depth: int = 2,
                 dropout: float = 0.1, ffn_expansion: int = 2):
        super().__init__()
        # n_heads 现在不再使用，只为兼容原参数
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.depth = depth
        self.ffn_expansion = ffn_expansion

        # patch_len → d_model
        self.proj_in = nn.Linear(patch_len, d_model)

        # 多层 MLP（对每个 patch 内部做 channel-mixing）
        blocks = []
        hidden_dim = d_model * ffn_expansion
        for _ in range(depth):
            blocks.append(
                nn.Sequential(
                    nn.Linear(d_model, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, d_model),
                    nn.Dropout(dropout)
                )
            )
        self.mlp_blocks = nn.ModuleList(blocks)

        self.drop = nn.Dropout(dropout)
        # lazy 构建 head
        self.head = None

    def _build_head_if_needed(self, num_patches: int, device):
        if self.head is None:
            in_dim = num_patches * self.d_model
            self.head = nn.Linear(in_dim, self.pred_len).to(device)

    def forward(self, x_seq):
        # x_seq: [B*C, L]
        Bc, L = x_seq.shape

        # 长度不够一个 patch，则后面补零
        if L < self.patch_len:
            pad_len = self.patch_len - L
            x_seq = torch.nn.functional.pad(x_seq, (0, pad_len))
            L = x_seq.shape[1]

        # 计算 patch 数量
        num_patches = 1 + (L - self.patch_len) // self.stride
        tokens = []
        for i in range(num_patches):
            s = i * self.stride
            e = s + self.patch_len
            tokens.append(x_seq[:, s:e].unsqueeze(1))  # [B*C, 1, patch_len]
        tokens = torch.cat(tokens, dim=1)  # [B*C, P, patch_len]

        # patch 内映射到 d_model
        h = self.proj_in(tokens)  # [B*C, P, d_model]

        # 逐层 Patch-MLP（带 residual）
        for block in self.mlp_blocks:
            h = h + block(h)

        h = self.drop(h)

        # lazy 构建 head
        self._build_head_if_needed(num_patches, x_seq.device)

        # flatten 所有 patch → 预测
        out = self.head(h.reshape(Bc, -1))  # [B*C, pred_len]
        return out


# -------------------- Trend head: 线性 / 低频 MLP --------------------
class DLinearHead(nn.Module):
    """Low-pass head for trend branch:
       - 默认是 Linear(L → pred_len)
       - 如果指定 hidden_dim > 0，则使用一层隐藏的 MLP 做低频趋势拟合
    """
    def __init__(self, seq_len: int, pred_len: int, hidden_dim: int = 0):
        super().__init__()
        if hidden_dim is None or hidden_dim <= 0:
            # 纯线性回归（等价于原来的 DLinear）
            self.model = nn.Linear(seq_len, pred_len)
        else:
            # 轻量级低频 MLP
            self.model = nn.Sequential(
                nn.Linear(seq_len, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, pred_len)
            )

    def forward(self, x_seq):  # [B*C, L]
        return self.model(x_seq)


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels,
                 kernel_size=3, dilation=1, dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            out_channels, out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )

        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels else None
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B*C, C_in, L]
        L = x.size(2)

        out = self.conv1(x)
        out = out[..., :L]    # 保持长度一致
        out = F.gelu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = out[..., :L]
        out = F.gelu(out)
        out = self.dropout(out)

        res = x if self.downsample is None else self.downsample(x)
        if res.size(2) != L:
            res = res[..., :L]

        return out + res


class TrendTCNHead(nn.Module):
    """
    趋势分支的 TCN Head：
    - 输入: [B*C, L]
    - 先做多层扩张卷积堆栈，感受野覆盖整个序列
    - 再用 Linear(L→pred_len) 外推
    """
    def __init__(self, seq_len: int, pred_len: int,
                 channels: int = 32,
                 kernel_size: int = 3,
                 num_layers: int = 4,
                 dropout: float = 0.2):
        super().__init__()

        layers = []
        in_ch = 1
        for i in range(num_layers):
            dilation = 2 ** i
            layers.append(
                TemporalBlock(
                    in_channels=in_ch,
                    out_channels=channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout
                )
            )
            in_ch = channels

        self.tcn = nn.Sequential(*layers)
        # 再压回 1 通道
        self.proj = nn.Conv1d(in_ch, 1, kernel_size=1)
        # 映射到预测长度
        self.head = nn.Linear(seq_len, pred_len)

    def forward(self, x_seq):   # [B*C, L]
        x = x_seq.unsqueeze(1)  # [B*C, 1, L]
        x = self.tcn(x)         # [B*C, C, L]
        x = self.proj(x)        # [B*C, 1, L]
        x = x.squeeze(1)        # [B*C, L]
        return self.head(x)     # [B*C, pred_len]


class TimeMLP(nn.Module):
    """
    Global Temporal MLP: models dependency along the time dimension L.
    Input:  [B*C, L]
    Output: [B*C, L]
    """
    def __init__(self, seq_len, expansion=2, dropout=0.1):
        super().__init__()
        hidden = seq_len * expansion
        self.mlp = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, seq_len)
        )

    def forward(self, x):  # x: [B*C, L]
        return x + self.mlp(x)


# -------------------- ChannelBlock + Corr-Aware Gate --------------------
class ChannelBlockWithGate(nn.Module):
    """
    轻量版 iTransformer 风格的通道混合模块 + Corr-Aware α 门控

    输入:
      x: [B, C, L]
      corr_strength: 标量 (float 或 0-d tensor)，基于原始输入计算的通道相关性

    流程:
      1) x: [B, C, L]
      2) proj_in: L -> d_model
      3) MultiheadAttention 在 C 维上做注意力 (token = variable)
      4) FFN
      5) proj_out: d_model -> L
      6) 残差融合: out = x + alpha * mix

    alpha 计算:
      alpha = sigmoid( k * (corr_strength - tau) )
    其中 k, tau 为可学习参数。
    """
    def __init__(self, seq_len: int, num_channels: int,
                 d_model: int = 64, num_heads: int = 4,
                 dropout: float = 0.1, name: str = "CDM"):
        super().__init__()
        self.seq_len = seq_len
        self.num_channels = num_channels
        self.d_model = d_model
        self.name = name

        # 投影到通道注意力空间
        self.proj_in = nn.Linear(seq_len, d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(d_model)

        self.proj_out = nn.Linear(d_model, seq_len)

        # Corr-Aware α 参数
        # alpha = sigmoid( k * (corr_strength - tau) )
        self.k = nn.Parameter(torch.tensor(8.0))   # 放大因子
        self.tau = nn.Parameter(torch.tensor(0.3)) # 中心阈值

        # debug
        self.print_count = 0
        self.max_print = 5

    def forward(self, x, corr_strength):
        """
        x: [B, C, L]
        corr_strength: float or tensor scalar
        """
        B, C, L = x.shape
        assert L == self.seq_len, f"ChannelBlockWithGate: seq_len mismatch, got {L}, expect {self.seq_len}"

        if not torch.is_tensor(corr_strength):
            corr_strength = torch.tensor(corr_strength, device=x.device, dtype=x.dtype)
        else:
            corr_strength = corr_strength.to(x.device, x.dtype)

        # 计算 alpha
        raw_alpha = self.k * (corr_strength - self.tau)
        alpha = torch.sigmoid(raw_alpha)  # scalar

        # Debug 打印
        if self.training and self.print_count < self.max_print:
            self.print_count += 1
            print(
                f"[CDM DEBUG][{self.name}] "
                f"corr_strength = {corr_strength.item():.4f}, "
                f"raw_alpha = {raw_alpha.item():.4f}, "
                f"alpha = {alpha.item():.4f}, "
                f"k = {self.k.item():.4f}, tau = {self.tau.item():.4f}"
            )

        # 通道维度上做 attention
        h = self.proj_in(x)  # [B, C, d_model]
        attn_out, _ = self.attn(h, h, h)  # [B, C, d_model]
        h = self.ln1(h + self.dropout(attn_out))
        ffn_out = self.ffn(h)
        h = self.ln2(h + ffn_out)
        mix = self.proj_out(h)  # [B, C, L]

        # Soft fusion: x + alpha * mix
        out = x + alpha * mix
        return out


# -------------------- Main Model --------------------
class Model(nn.Module):
    """
    AutoWavelet (seasonal & trend) +
      * Seasonal: basis×level grid + cross-level attention + gating → [B*C,L]
                 → TimeMLP → (可选 ChannelBlockWithGate) → PatchHead → [B*C,pred]
      * Trend:   basis×level grid + cross-level attention + gating → [B*C,L]
                 → TimeMLP → (可选 ChannelBlockWithGate) → TCN/DLinear → [B*C,pred]
      * Fuse (add in prediction space) → [B, pred, C] → RevIN denorm
    """
    def __init__(self, configs):
        super().__init__()
        # basics
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in

        # candidates
        assert hasattr(configs, 'wavelet_levels') and len(configs.wavelet_levels) > 0
        assert hasattr(configs, 'wavelet_basis') and len(configs.wavelet_basis) > 0
        self.wavelet_levels = list(configs.wavelet_levels)
        self.wavelet_basis = list(configs.wavelet_basis)
        self.num_levels = len(self.wavelet_levels)
        self.num_basis = len(self.wavelet_basis)

        # encoders grid: basis x level
        self.encoder_grid = nn.ModuleList([
            Encoder(
                enc_in=configs.enc_in,
                seq_len=configs.seq_len,
                level=level,
                wavelet=basis,
                dropout=configs.dropout,
                individual=configs.individual_factor,
                mode=configs.mode  # should be 'add'
            )
            for basis in self.wavelet_basis
            for level in self.wavelet_levels
        ])

        # cross-level attention (seasonal/trend 独立)
        heads = getattr(configs, 'attn_heads', 4)
        attn_drop = getattr(configs, 'attn_dropout', 0.1)
        ffn_exp = getattr(configs, 'attn_ffn_expansion', 2)
        self.xattn_seasonal = CrossLevelBlock(self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp)
        self.xattn_trend = CrossLevelBlock(self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp)

        # Global Time MLP（两个分支各一份）
        self.time_mlp_season = TimeMLP(self.seq_len, expansion=2, dropout=configs.dropout)
        self.time_mlp_trend = TimeMLP(self.seq_len, expansion=2, dropout=configs.dropout)

        # gate over basis×level (shared per-sample)
        gate_hidden = 64
        self.bl_gate_season = nn.Sequential(
            nn.Linear(2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, self.num_basis * self.num_levels)
        )
        self.bl_gate_trend = nn.Sequential(
            nn.Linear(2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, self.num_basis * self.num_levels)
        )

        # heads
        # seasonal → PatchHead(MLP)
        p_len = getattr(configs, 'patch_len', 16)
        p_stride = getattr(configs, 'patch_stride', 8)
        p_dim = getattr(configs, 'patch_d_model', 128)
        p_heads = getattr(configs, 'patch_heads', 4)  # 现在不再使用，只占位
        p_layers = getattr(configs, 'patch_layers', 2)
        p_drop = getattr(configs, 'patch_dropout', 0.1)
        p_ffn = getattr(configs, 'patch_ffn_expansion', 2)
        self.season_head = PatchHead(
            pred_len=self.pred_len,
            patch_len=p_len, stride=p_stride,
            d_model=p_dim, n_heads=p_heads, depth=p_layers,
            dropout=p_drop, ffn_expansion=p_ffn
        )

        # trend → Trend-TCN（默认） or DLinear（可选）
        trend_hidden = getattr(configs, 'trend_hidden', 0)
        trend_type = getattr(configs, 'trend_type', 'tcn')  # 新增配置项，可不传，默认 tcn

        if trend_type == 'linear':
            self.trend_head = DLinearHead(self.seq_len, self.pred_len, hidden_dim=trend_hidden)
        else:
            tcn_channels = getattr(configs, 'trend_tcn_channels', 32)
            tcn_layers = getattr(configs, 'trend_tcn_layers', 4)
            tcn_kernel = getattr(configs, 'trend_tcn_kernel', 3)
            tcn_dropout = getattr(configs, 'trend_tcn_dropout', configs.dropout)

            self.trend_head = TrendTCNHead(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                channels=tcn_channels,
                kernel_size=tcn_kernel,
                num_layers=tcn_layers,
                dropout=tcn_dropout
            )

        # ChannelBlock 开关 & 超参
        self.use_channel_block_season = getattr(configs, 'use_channel_block_season', False)
        self.use_channel_block_trend = getattr(configs, 'use_channel_block_trend', False)

        ch_d_model = getattr(configs, 'channel_d_model', 64)
        ch_heads = getattr(configs, 'channel_heads', 4)
        ch_dropout = getattr(configs, 'channel_dropout', 0.1)

        if self.use_channel_block_season:
            self.cblock_season = ChannelBlockWithGate(
                seq_len=self.seq_len,
                num_channels=self.channels,
                d_model=ch_d_model,
                num_heads=ch_heads,
                dropout=ch_dropout,
                name="CDM-Seasonal"
            )
        else:
            self.cblock_season = None

        if self.use_channel_block_trend:
            self.cblock_trend = ChannelBlockWithGate(
                seq_len=self.seq_len,
                num_channels=self.channels,
                d_model=ch_d_model,
                num_heads=ch_heads,
                dropout=ch_dropout,
                name="CDM-Trend"
            )
        else:
            self.cblock_trend = None

        # misc
        self.dropout = nn.Dropout(p=configs.dropout)
        self.decomp = series_decomp(configs.kernel_size)
        self.revin = RevIN(configs.enc_in, affine=False, subtract_last=False)

    # ---- gating helpers ----
    def _global_stats(self, x_norm):
        # x_norm: [B, L, C]
        mu = x_norm.mean(dim=(1, 2))
        sigma = x_norm.std(dim=(1, 2)) + 1e-6
        return torch.stack([mu, sigma], dim=-1)  # [B, 2]

    def _build_bl_gates(self, feats, which='season'):
        if which == 'season':
            logits = self.bl_gate_season(feats)
        else:
            logits = self.bl_gate_trend(feats)
        logits = logits.view(-1, self.num_basis, self.num_levels)    # [B, Bn, Ln]
        gates_flat = torch.softmax(logits.view(logits.shape[0], -1), dim=-1)
        gates = gates_flat.view(logits.shape[0], self.num_basis, self.num_levels)
        return gates

    def _compute_corr_strength_from_raw(self, x_norm):
        """
        基于原始 RevIN-normalized 输入 x_norm 计算 batch-level 通道相关性强度
        x_norm: [B, L, C]
        返回: float 标量
        """
        B, L, C = x_norm.shape
        # 合并时间和 batch 维度，按通道计算相关性
        X = x_norm.reshape(B * L, C)  # [N, C]
        X = X - X.mean(dim=0, keepdim=True)
        N = X.shape[0]

        cov = (X.T @ X) / (N - 1 + 1e-6)  # [C, C]
        var = cov.diag().clamp_min(1e-6)
        std = var.sqrt()
        denom = std[:, None] * std[None, :] + 1e-6
        corr = cov / denom  # [C, C]

        # off-diagonal mean |corr|
        mask = ~torch.eye(C, dtype=torch.bool, device=corr.device)
        corr_strength = corr.abs()[mask].mean()  # scalar tensor
        return corr_strength.item()

    def forward(self, x_enc):
        # x_enc: [B, L, C]
        B, L, C = x_enc.shape
        assert L == self.seq_len, f"input seq_len mismatch: got {L}, expect {self.seq_len}"
        assert C == self.channels, f"input channels mismatch: got {C}, expect {self.channels}"

        # RevIN
        x_norm = self.revin(x_enc, 'norm')  # [B, L, C]

        # 基于原始输入计算通道相关性强度 (供 ChannelBlock 使用)
        corr_strength = self._compute_corr_strength_from_raw(x_norm)

        # Decomposition
        seasonal_init, trend_init = self.decomp(x_norm)  # [B, L, C]

        # Prepare BC×L
        trend_bc = trend_init.permute(0, 2, 1).reshape(B * C, L)
        seasonal_bc = seasonal_init.permute(0, 2, 1).reshape(B * C, L)

        # Run encoder grid -> [B*C, L, Bn, Ln]
        S = seasonal_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)
        T = trend_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)
        idx = 0
        for b in range(self.num_basis):
            for l in range(self.num_levels):
                s_out, t_out = self.encoder_grid[idx](seasonal_bc, trend_bc)  # [B*C, L]
                S[:, :, b, l] = s_out
                T[:, :, b, l] = t_out
                idx += 1

        # Cross-Level Attention（按分支）
        S = self.xattn_seasonal(S)
        T = self.xattn_trend(T)

        # Shared gates
        feats = self._global_stats(x_norm)                     # [B, 2]
        gates_s = self._build_bl_gates(feats, which='season')  # [B, Bn, Ln]
        gates_t = self._build_bl_gates(feats, which='trend')   # [B, Bn, Ln]
        gates_s_bc = gates_s[:, None, :, :].repeat(1, C, 1, 1).reshape(
            B * C, 1, self.num_basis, self.num_levels
        )
        gates_t_bc = gates_t[:, None, :, :].repeat(1, C, 1, 1).reshape(
            B * C, 1, self.num_basis, self.num_levels
        )

        # Weighted sum over basis & level -> [B*C, L]
        S = (S * gates_s_bc).sum(dim=(2, 3))
        T = (T * gates_t_bc).sum(dim=(2, 3))

        # Global Temporal Modeling
        S = self.time_mlp_season(S)  # [B*C, L]
        T = self.time_mlp_trend(T)   # [B*C, L]

        # -------- ChannelBlockWithGate（可选）---------
        if self.cblock_season is not None:
            S_bc = S.view(B, C, L)
            S_bc = self.cblock_season(S_bc, corr_strength)  # [B, C, L]
            S = S_bc.view(B * C, L)

        if self.cblock_trend is not None:
            T_bc = T.view(B, C, L)
            T_bc = self.cblock_trend(T_bc, corr_strength)   # [B, C, L]
            T = T_bc.view(B * C, L)

        # Heads
        S_pred = self.season_head(S)            # [B*C, pred_len]
        T_pred = self.trend_head(T)             # [B*C, pred_len]

        # Fuse in prediction space
        Y_pred = self.dropout(S_pred + T_pred)  # [B*C, pred_len]

        # Back to [B, pred_len, C]
        out = Y_pred.view(B, C, self.pred_len).permute(0, 2, 1)
        # RevIN denorm
        out = self.revin(out, 'denorm')
        return out
