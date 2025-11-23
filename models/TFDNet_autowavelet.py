import torch
from torch import nn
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
    Auto Wavelet Structure Search (AWSS):
      - Automatic selection over multiple wavelet *basis* and *levels* with shared (global) softmax gating.
      - Seasonal/Trend decomposition preserved.

    Differences vs v1:
      * Replace fixed MLP level fusion with input-adaptive gates over basis x levels (shared across channels).
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        # Basic
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = getattr(configs, 'output_attention', False)
        self.channels = configs.enc_in

        # Candidates (must be provided in configs)
        assert hasattr(configs, 'wavelet_levels') and len(configs.wavelet_levels) > 0, \
            "configs.wavelet_levels must be a non-empty list, e.g., [1,2,3,4]"
        assert hasattr(configs, 'wavelet_basis') and len(configs.wavelet_basis) > 0, \
            "configs.wavelet_basis must be a non-empty list, e.g., ['db4','coif5','sym6']"

        self.wavelet_levels = list(configs.wavelet_levels)
        self.wavelet_basis = list(configs.wavelet_basis)
        self.num_levels = len(self.wavelet_levels)
        self.num_basis = len(self.wavelet_basis)

        # Build Encoder grid: basis x level
        self.encoder_grid = nn.ModuleList([
            Encoder(
                enc_in=configs.enc_in,
                seq_len=configs.seq_len,
                level=level,
                wavelet=basis,
                dropout=configs.dropout,
                individual=configs.individual_factor,
                mode=configs.mode  # must be 'add' for current WaveletEncoder
            )
            for basis in self.wavelet_basis
            for level in self.wavelet_levels
        ])

        # Shared gating (global over all channels):
        # Use compact global stats from normalized input (mean, std) as features per sample.
        # Produce logits for all basis x levels; softmax over that set.
        gate_hidden = 64
        self.bl_gate = nn.Sequential(
            nn.Linear(2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, self.num_basis * self.num_levels)
        )

        # Forecast head
        self.dropout = nn.Dropout(p=configs.dropout)
        self.linear1 = nn.Linear(configs.seq_len, configs.pred_len)

        # Decomposition & RevIN
        self.decompsition = series_decomp(configs.kernel_size)
        self.revin_layer = RevIN(configs.enc_in, affine=False, subtract_last=False)

    # ---- Gating helpers ----
    def _global_stats(self, x_norm):
        """
        x_norm: [B, L, C]
        Return per-sample 2-dim feature (mean, std) aggregated over (L,C): [B, 2]
        """
        mu = x_norm.mean(dim=(1, 2))
        sigma = x_norm.std(dim=(1, 2)) + 1e-6
        return torch.stack([mu, sigma], dim=-1)  # [B, 2]

    def _build_bl_gates(self, x_norm):
        """Shared (global) gate over Basis x Level for each sample. Returns [B, num_basis, num_levels]."""
        feats = self._global_stats(x_norm)                  # [B, 2]
        logits = self.bl_gate(feats)                        # [B, BxL]
        logits = logits.view(-1, self.num_basis, self.num_levels)  # [B, B, L]
        # flatten basis x level
        logits_flat = logits.view(logits.shape[0], -1)  # [B, num_basis*num_levels]
        gates_flat = torch.softmax(logits_flat, dim=-1)  # [B, num_basis*num_levels]
        gates = gates_flat.view(logits.shape[0], self.num_basis, self.num_levels)

        # The above softmax over 2 dims at once normalizes across the grid.
        # Equivalent to softmax over flattened vector of size B*L.
        return gates

    def forward(self, x_enc):
        """
        x_enc: [B, L, C]
        return: [B, pred_len, C]
        """
        B, L, C = x_enc.shape

        # RevIN
        x_norm = self.revin_layer(x_enc, 'norm')

        # Decompose
        seasonal_init, trend_init = self.decompsition(x_norm)  # [B,L,C] each

        # Prepare [B*C, L]
        trend_bc = trend_init.permute(0, 2, 1).reshape(B * C, L)
        seasonal_bc = seasonal_init.permute(0, 2, 1).reshape(B * C, L)

        # Run encoder grid
        # Collect into tensor [B*C, L, num_basis, num_levels] each for seasonal and trend
        out_seasonal = seasonal_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)
        out_trend = trend_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)

        idx = 0
        for b in range(self.num_basis):
            for l in range(self.num_levels):
                s_out, t_out = self.encoder_grid[idx](seasonal_bc, trend_bc)  # [B*C, L]
                out_seasonal[:, :, b, l] = s_out
                out_trend[:, :, b, l] = t_out
                idx += 1

        # Build gates per sample, shared across channels
        # gates_bl: [B, num_basis, num_levels]
        gates_bl = self._build_bl_gates(x_norm)

        # Broadcast gates to [B*C, 1, num_basis, num_levels]
        gates_bl_bc = gates_bl[:, None, :, :].repeat(1, C, 1, 1)      # [B, C, Bn, Ln]
        gates_bl_bc = gates_bl_bc.reshape(B * C, 1, self.num_basis, self.num_levels)

        # Weighted sum over basis & level
        out_seasonal = (out_seasonal * gates_bl_bc).sum(dim=(2, 3))  # [B*C, L]
        out_trend = (out_trend * gates_bl_bc).sum(dim=(2, 3))        # [B*C, L]

        # Combine & project to pred_len
        out = out_seasonal + out_trend                               # [B*C, L]
        out = self.linear1(out)                                      # [B*C, pred_len]
        out = self.dropout(out)

        # Reshape back to [B, pred_len, C]
        out = out.view(B, C, self.pred_len).permute(0, 2, 1)

        # RevIN denorm
        out = self.revin_layer(out, 'denorm')
        return out
