import torch
from torch import nn
import torch.nn.functional as F
import torch.fft  # 必须导入
from layers.Wavelet_Enc import WaveletEncoder as Encoder
from layers.RevIN import RevIN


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
    """Attention across (basis×level) grid; keeps time axis intact."""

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


# -------------------- Trend Heads --------------------

class DLinearHead(nn.Module):
    """Simple Linear Head for Trend (Most Robust for small datasets like ETTh1)"""

    def __init__(self, seq_len: int, pred_len: int, hidden_dim: int = 0):
        super().__init__()
        if hidden_dim is None or hidden_dim <= 0:
            self.model = nn.Linear(seq_len, pred_len)
        else:
            self.model = nn.Sequential(
                nn.Linear(seq_len, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, pred_len)
            )

    def forward(self, x_seq):
        return self.model(x_seq)


class MultiScaleTrendHead(nn.Module):
    """Multi-Scale Linear Head: Fuses trends from original and downsampled resolutions."""

    def __init__(self, seq_len, pred_len, dropout=0.1):
        super().__init__()
        self.linear_1 = nn.Linear(seq_len, pred_len)
        self.pool_2 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.linear_2 = nn.Linear(seq_len // 2, pred_len)
        self.weights = nn.Parameter(torch.ones(2) / 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out1 = self.linear_1(x)
        x_2 = x.unsqueeze(1)
        x_2 = self.pool_2(x_2).squeeze(1)
        out2 = self.linear_2(x_2)
        w = torch.softmax(self.weights, dim=0)
        return self.dropout(out1 * w[0] + out2 * w[1])


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        L = x.size(2)
        out = self.dropout(F.gelu(self.conv1(x)[..., :L]))
        out = self.dropout(F.gelu(self.conv2(out)[..., :L]))
        res = x if self.downsample is None else self.downsample(x)
        return out + res[..., :L]


class TrendTCNHead(nn.Module):
    """TCN Head for Trend"""

    def __init__(self, seq_len, pred_len, channels=32, kernel_size=3, num_layers=4, dropout=0.2):
        super().__init__()
        layers = []
        in_ch = 1
        for i in range(num_layers):
            layers.append(TemporalBlock(in_ch, channels, kernel_size, dilation=2 ** i, dropout=dropout))
            in_ch = channels
        self.tcn = nn.Sequential(*layers)
        self.proj = nn.Conv1d(in_ch, 1, 1)
        self.head = nn.Linear(seq_len, pred_len)

    def forward(self, x_seq):
        x = self.tcn(x_seq.unsqueeze(1))
        return self.head(self.proj(x).squeeze(1))


# -------------------- Seasonal Head (PatchV6: Fourier Mixer) --------------------

class FourierMixerBlock(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # FFN for Channel Mixing
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B*C, num_patches, d_model]
        B, N, D = x.shape

        # 1. Spectral Token Mixing (FFT -> IFFT)
        residual = x
        x = self.norm1(x)

        # RFFT: Real to Complex
        x_f = torch.fft.rfft(x, dim=1, norm='ortho')
        # IRFFT: Complex to Real (Implicitly mixes all tokens globally)
        out = torch.fft.irfft(x_f, n=N, dim=1, norm='ortho')

        x = residual + self.dropout(out)

        # 2. Channel Mixing (MLP)
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x
        return x


class FourierPatchHead(nn.Module):
    """
    PatchV6 Head: Uses Fourier Transform for parameter-free global token mixing.
    Efficient and robust for seasonality.
    """

    def __init__(self, pred_len: int, patch_len: int = 16, stride: int = 8,
                 d_model: int = 128, depth: int = 2, dropout: float = 0.1):
        super().__init__()
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model

        self.proj_in = nn.Linear(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            FourierMixerBlock(d_model, dropout) for _ in range(depth)
        ])

        self.head = None

    def _build_head_if_needed(self, num_patches, device):
        if self.head is None:
            self.head = nn.Linear(num_patches * self.d_model, self.pred_len).to(device)

    def forward(self, x_seq):
        # x_seq: [B*C, L]
        Bc, L = x_seq.shape

        # Padding
        if L < self.patch_len:
            pad_len = self.patch_len - L
            x_seq = F.pad(x_seq, (0, pad_len))
            L = x_seq.shape[1]

        # Patching
        num_patches = 1 + (L - self.patch_len) // self.stride
        tokens = []
        for i in range(num_patches):
            s = i * self.stride
            e = s + self.patch_len
            tokens.append(x_seq[:, s:e].unsqueeze(1))
        tokens = torch.cat(tokens, dim=1)  # [B*C, P, patch_len]

        # Projection
        x = self.proj_in(tokens)  # [B*C, P, d_model]
        x = self.dropout(x)

        # Fourier Mixing Blocks
        for block in self.blocks:
            x = block(x)

        # Final Prediction
        self._build_head_if_needed(num_patches, x_seq.device)
        x = x.reshape(Bc, -1)
        return self.head(x)


# -------------------- Global Time MLP --------------------
class TimeMLP(nn.Module):
    """Global Temporal MLP: models dependency along the time dimension L."""

    def __init__(self, seq_len, expansion=2, dropout=0.1):
        super().__init__()
        hidden = seq_len * expansion
        self.mlp = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, seq_len)
        )

    def forward(self, x):
        return x + self.mlp(x)


# -------------------- Main Model --------------------
class Model(nn.Module):
    """
    TFDNet PatchV6:
      * Seasonal: FourierPatchHead (FFT-based Mixing)
      * Trend: Flexible (Default DLinear/MultiScale)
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

        # encoders grid
        self.encoder_grid = nn.ModuleList([
            Encoder(
                enc_in=configs.enc_in, seq_len=configs.seq_len, level=level,
                wavelet=basis, dropout=configs.dropout,
                individual=configs.individual_factor, mode=configs.mode
            )
            for basis in self.wavelet_basis
            for level in self.wavelet_levels
        ])

        # cross-level attention
        heads = getattr(configs, 'attn_heads', 4)
        attn_drop = getattr(configs, 'attn_dropout', 0.1)
        ffn_exp = getattr(configs, 'attn_ffn_expansion', 2)
        self.xattn_seasonal = CrossLevelBlock(self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp)
        self.xattn_trend = CrossLevelBlock(self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp)

        # Global Time MLP
        self.time_mlp_season = TimeMLP(self.seq_len, expansion=2, dropout=configs.dropout)
        self.time_mlp_trend = TimeMLP(self.seq_len, expansion=2, dropout=configs.dropout)

        # gates
        gate_hidden = 64
        self.bl_gate_season = nn.Sequential(
            nn.Linear(2, gate_hidden), nn.GELU(),
            nn.Linear(gate_hidden, self.num_basis * self.num_levels)
        )
        self.bl_gate_trend = nn.Sequential(
            nn.Linear(2, gate_hidden), nn.GELU(),
            nn.Linear(gate_hidden, self.num_basis * self.num_levels)
        )

        # ---------------- V6 Heads Configuration ----------------

        # 1. Seasonal: Fourier Patch Head
        p_len = getattr(configs, 'patch_len', 16)
        p_stride = getattr(configs, 'patch_stride', 8)
        p_dim = getattr(configs, 'patch_d_model', 128)  # 推荐在脚本中设为 128
        p_layers = getattr(configs, 'patch_layers', 2)  # 推荐 2-3
        p_drop = getattr(configs, 'patch_dropout', 0.1)

        self.season_head = FourierPatchHead(
            pred_len=self.pred_len,
            patch_len=p_len, stride=p_stride,
            d_model=p_dim, depth=p_layers,
            dropout=p_drop
        )

        # 2. Trend: Configurable
        trend_type = getattr(configs, 'trend_type', 'linear')  # 默认 linear 最稳健
        trend_hidden = getattr(configs, 'trend_hidden', 0)

        if trend_type == 'multiscale':
            self.trend_head = MultiScaleTrendHead(
                seq_len=self.seq_len, pred_len=self.pred_len, dropout=configs.dropout
            )
        elif trend_type == 'tcn':
            tcn_channels = getattr(configs, 'trend_tcn_channels', 32)
            tcn_layers = getattr(configs, 'trend_tcn_layers', 4)
            tcn_kernel = getattr(configs, 'trend_tcn_kernel', 3)
            tcn_dropout = getattr(configs, 'trend_tcn_dropout', configs.dropout)
            self.trend_head = TrendTCNHead(
                seq_len=self.seq_len, pred_len=self.pred_len,
                channels=tcn_channels, num_layers=tcn_layers,
                kernel_size=tcn_kernel, dropout=tcn_dropout
            )
        else:
            # Default to DLinear
            self.trend_head = DLinearHead(self.seq_len, self.pred_len, hidden_dim=trend_hidden)

        # misc
        self.dropout = nn.Dropout(p=configs.dropout)
        self.decomp = series_decomp(configs.kernel_size)
        self.revin = RevIN(configs.enc_in, affine=False, subtract_last=False)

    # ---- gating helpers ----
    def _global_stats(self, x_norm):
        mu = x_norm.mean(dim=(1, 2))
        sigma = x_norm.std(dim=(1, 2)) + 1e-6
        return torch.stack([mu, sigma], dim=-1)

    def _build_bl_gates(self, feats, which='season'):
        if which == 'season':
            logits = self.bl_gate_season(feats)
        else:
            logits = self.bl_gate_trend(feats)
        logits = logits.view(-1, self.num_basis, self.num_levels)
        gates_flat = torch.softmax(logits.view(logits.shape[0], -1), dim=-1)
        gates = gates_flat.view(logits.shape[0], self.num_basis, self.num_levels)
        return gates

    def forward(self, x_enc):
        B, L, C = x_enc.shape
        x_norm = self.revin(x_enc, 'norm')
        seasonal_init, trend_init = self.decomp(x_norm)

        trend_bc = trend_init.permute(0, 2, 1).reshape(B * C, L)
        seasonal_bc = seasonal_init.permute(0, 2, 1).reshape(B * C, L)

        S = seasonal_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)
        T = trend_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)

        idx = 0
        for b in range(self.num_basis):
            for l in range(self.num_levels):
                s_out, t_out = self.encoder_grid[idx](seasonal_bc, trend_bc)
                S[:, :, b, l] = s_out
                T[:, :, b, l] = t_out
                idx += 1

        S = self.xattn_seasonal(S)
        T = self.xattn_trend(T)

        feats = self._global_stats(x_norm)
        gates_s = self._build_bl_gates(feats, 'season')
        gates_t = self._build_bl_gates(feats, 'trend')
        gates_s_bc = gates_s[:, None, :, :].repeat(1, C, 1, 1).reshape(B * C, 1, self.num_basis, self.num_levels)
        gates_t_bc = gates_t[:, None, :, :].repeat(1, C, 1, 1).reshape(B * C, 1, self.num_basis, self.num_levels)

        S = (S * gates_s_bc).sum(dim=(2, 3))
        T = (T * gates_t_bc).sum(dim=(2, 3))

        S = self.time_mlp_season(S)
        T = self.time_mlp_trend(T)

        S_pred = self.season_head(S)
        T_pred = self.trend_head(T)

        Y_pred = self.dropout(S_pred + T_pred)
        out = Y_pred.view(B, C, self.pred_len).permute(0, 2, 1)
        out = self.revin(out, 'denorm')
        return out