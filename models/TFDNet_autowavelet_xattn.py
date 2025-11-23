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


class CrossLevelBlock(nn.Module):
    """
    Cross-Level Self-Attention over the (basis x level) axis for each time step.

    Input features are expected as [B*C, L, Bn, Ln]. We first reshape to
    [B*C, Bn*Ln, L] and treat the (basis x level) grid as the token sequence, with
    embedding dimension L. Then apply MHA + FFN + residual.
    """
    def __init__(self, seq_len: int, num_heads: int = 4, dropout: float = 0.1, ffn_expansion: int = 2):
        super().__init__()
        self.seq_len = seq_len
        self.mha = nn.MultiheadAttention(embed_dim=seq_len, num_heads=num_heads, dropout=dropout, batch_first=True)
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
        # x_bl: [B*C, L, Bn, Ln]
        Bc, L, Bn, Ln = x_bl.shape
        tokens = x_bl.permute(0, 2, 3, 1).contiguous().view(Bc, Bn * Ln, L)  # [B*C, Bn*Ln, L]
        attn_out, _ = self.mha(tokens, tokens, tokens)                       # [B*C, Bn*Ln, L]
        tokens = self.ln1(tokens + self.dropout(attn_out))
        ffn_out = self.ffn(tokens)
        tokens = self.ln2(tokens + self.dropout(ffn_out))                    # [B*C, Bn*Ln, L]
        x_bl = tokens.view(Bc, Bn, Ln, L).permute(0, 3, 1, 2).contiguous()   # [B*C, L, Bn, Ln]
        return x_bl


class Model(nn.Module):
    """
    Auto Wavelet Structure Search with Cross-Level Attention (AWSS-XAttn):
      - Automatic selection over multiple wavelet *basis* and *levels* (global shared softmax gating)
      - Seasonal/Trend decomposition preserved
      - Cross-Level Self-Attention over basis×level grid before gating fusion
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        # Basic
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in

        # Candidates (must be provided)
        assert hasattr(configs, 'wavelet_levels') and len(configs.wavelet_levels) > 0
        assert hasattr(configs, 'wavelet_basis') and len(configs.wavelet_basis) > 0
        self.wavelet_levels = list(configs.wavelet_levels)
        self.wavelet_basis = list(configs.wavelet_basis)
        self.num_levels = len(self.wavelet_levels)
        self.num_basis = len(self.wavelet_basis)

        # Encoders grid: basis x level
        self.encoder_grid = nn.ModuleList([
            Encoder(
                enc_in=configs.enc_in,
                seq_len=configs.seq_len,
                level=level,
                wavelet=basis,
                dropout=configs.dropout,
                individual=configs.individual_factor,
                mode=configs.mode  # must be 'add'
            )
            for basis in self.wavelet_basis
            for level in self.wavelet_levels
        ])

        # Cross-Level Attention blocks for seasonal and trend
        heads = getattr(configs, 'attn_heads', 4)
        attn_drop = getattr(configs, 'attn_dropout', 0.1)
        ffn_exp = getattr(configs, 'attn_ffn_expansion', 2)
        self.xattn_seasonal = CrossLevelBlock(self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp)
        self.xattn_trend = CrossLevelBlock(self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp)

        # Shared gating over basis×level (global per sample)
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
        # x_norm: [B, L, C] -> [B, 2] of (mean, std) over (L, C)
        mu = x_norm.mean(dim=(1, 2))
        sigma = x_norm.std(dim=(1, 2)) + 1e-6
        return torch.stack([mu, sigma], dim=-1)

    def _build_bl_gates(self, x_norm):
        feats = self._global_stats(x_norm)                           # [B, 2]
        logits = self.bl_gate(feats)                                 # [B, B*L]
        logits = logits.view(-1, self.num_basis, self.num_levels)    # [B, Bn, Ln]
        # Flatten and softmax for older torch versions
        logits_flat = logits.view(logits.shape[0], -1)               # [B, Bn*Ln]
        gates_flat = torch.softmax(logits_flat, dim=-1)              # [B, Bn*Ln]
        gates = gates_flat.view(logits.shape[0], self.num_basis, self.num_levels)
        return gates

    def forward(self, x_enc):
        """x_enc: [B, L, C] -> out: [B, pred_len, C]"""
        B, L, C = x_enc.shape
        # RevIN
        x_norm = self.revin_layer(x_enc, 'norm')
        # Decomposition
        seasonal_init, trend_init = self.decompsition(x_norm)  # [B, L, C]
        # Prepare [B*C, L]
        trend_bc = trend_init.permute(0, 2, 1).reshape(B * C, L)
        seasonal_bc = seasonal_init.permute(0, 2, 1).reshape(B * C, L)

        # Run encoder grid -> collect as [B*C, L, Bn, Ln]
        out_seasonal = seasonal_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)
        out_trend = trend_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)
        idx = 0
        for b in range(self.num_basis):
            for l in range(self.num_levels):
                s_out, t_out = self.encoder_grid[idx](seasonal_bc, trend_bc)  # [B*C, L]
                out_seasonal[:, :, b, l] = s_out
                out_trend[:, :, b, l] = t_out
                idx += 1

        # Cross-Level Attention before fusion
        out_seasonal = self.xattn_seasonal(out_seasonal)  # [B*C, L, Bn, Ln]
        out_trend = self.xattn_trend(out_trend)          # [B*C, L, Bn, Ln]

        # Build gates (shared across channels) and broadcast
        gates_bl = self._build_bl_gates(x_norm)                                  # [B, Bn, Ln]
        gates_bl_bc = gates_bl[:, None, :, :].repeat(1, C, 1, 1)                 # [B, C, Bn, Ln]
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
