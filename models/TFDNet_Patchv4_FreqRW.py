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


# -------------------- cross-(basis x level) attention --------------------
class CrossLevelBlock(nn.Module):
    """Attention across (basis x level) grid; keeps time axis intact.
    Input:  [B*C, L, Bn, Ln] -> tokens [B*C, Bn*Ln, L] (embed=L)
    Output: [B*C, L, Bn, Ln]
    """
    def __init__(self, seq_len: int, num_heads: int = 4, dropout: float = 0.1, ffn_expansion: int = 2):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=seq_len,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(seq_len)
        self.ffn = nn.Sequential(
            nn.Linear(seq_len, seq_len * ffn_expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(seq_len * ffn_expansion, seq_len),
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


# -------------------- Weak Channel-wise Attention Block --------------------
class ChannelAttnBlock(nn.Module):
    """Channel-wise Transformer (weak):
      - token dimension = channels (C)
      - embedding dimension = time length (L)
      - use residual scaling gamma to avoid overfitting
    Input:  x_bc: [B*C, L]
    Output: [B*C, L]
    """
    def __init__(self, num_channels: int, seq_len: int,
                 num_heads: int = 2, dropout: float = 0.3, ffn_expansion: int = 1):
        super().__init__()
        self.num_channels = num_channels
        self.seq_len = seq_len

        assert seq_len % num_heads == 0, "seq_len must be divisible by num_heads for MultiheadAttention."

        self.mha = nn.MultiheadAttention(
            embed_dim=seq_len,   # embed = time length L
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln1 = nn.LayerNorm(seq_len)
        self.dropout = nn.Dropout(dropout)

        hidden = seq_len * ffn_expansion
        self.ffn = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, seq_len),
        )
        self.ln2 = nn.LayerNorm(seq_len)

        # residual scaling (key: weaken the effect)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_bc):
        Bc, L = x_bc.shape
        B = Bc // self.num_channels
        C = self.num_channels
        assert B * C == Bc, "Batch*Channels mismatch in ChannelAttnBlock."

        # [B, C, L]
        x = x_bc.view(B, C, L)

        attn_out, _ = self.mha(x, x, x)   # [B, C, L]
        x = self.ln1(x + self.gamma * self.dropout(attn_out))

        ff_out = self.ffn(x)
        x = self.ln2(x + self.gamma * self.dropout(ff_out))

        return x.view(Bc, L)


# -------------------- Patch-MLP Head --------------------
class PatchHead(nn.Module):
    """Time-axis patching head for seasonal branch.

    Input:  [B*C, L]
    Output: [B*C, pred_len]
    """
    def __init__(self, pred_len: int, patch_len: int = 16, stride: int = 8,
                 d_model: int = 128, n_heads: int = 4, depth: int = 2,
                 dropout: float = 0.1, ffn_expansion: int = 2):
        super().__init__()
        # n_heads is unused here, kept for config compatibility
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.depth = depth
        self.ffn_expansion = ffn_expansion

        self.proj_in = nn.Linear(patch_len, d_model)

        blocks = []
        hidden_dim = d_model * ffn_expansion
        for _ in range(depth):
            blocks.append(
                nn.Sequential(
                    nn.Linear(d_model, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, d_model),
                    nn.Dropout(dropout),
                )
            )
        self.mlp_blocks = nn.ModuleList(blocks)

        self.drop = nn.Dropout(dropout)
        self.head = None

    def _build_head_if_needed(self, num_patches: int, device):
        if self.head is None:
            in_dim = num_patches * self.d_model
            self.head = nn.Linear(in_dim, self.pred_len).to(device)

    def forward(self, x_seq):
        Bc, L = x_seq.shape

        if L < self.patch_len:
            pad_len = self.patch_len - L
            x_seq = torch.nn.functional.pad(x_seq, (0, pad_len))
            L = x_seq.shape[1]

        num_patches = 1 + (L - self.patch_len) // self.stride
        tokens = []
        for i in range(num_patches):
            s = i * self.stride
            e = s + self.patch_len
            tokens.append(x_seq[:, s:e].unsqueeze(1))
        tokens = torch.cat(tokens, dim=1)  # [B*C, P, patch_len]

        h = self.proj_in(tokens)  # [B*C, P, d_model]
        for block in self.mlp_blocks:
            h = h + block(h)
        h = self.drop(h)

        self._build_head_if_needed(num_patches, x_seq.device)
        out = self.head(h.reshape(Bc, -1))
        return out


class DLinearHead(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, hidden_dim: int = 0):
        super().__init__()
        if hidden_dim is None or hidden_dim <= 0:
            self.model = nn.Linear(seq_len, pred_len)
        else:
            self.model = nn.Sequential(
                nn.Linear(seq_len, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, pred_len),
            )

    def forward(self, x_seq):
        return self.model(x_seq)


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels,
                 kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.conv2 = nn.Conv1d(
            out_channels, out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )

        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels else None
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        L = x.size(2)

        out = self.conv1(x)
        out = out[..., :L]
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
                    dropout=dropout,
                )
            )
            in_ch = channels

        self.tcn = nn.Sequential(*layers)
        self.proj = nn.Conv1d(in_ch, 1, kernel_size=1)
        self.head = nn.Linear(seq_len, pred_len)

    def forward(self, x_seq):
        x = x_seq.unsqueeze(1)
        x = self.tcn(x)
        x = self.proj(x)
        x = x.squeeze(1)
        return self.head(x)


class TimeMLP(nn.Module):
    def __init__(self, seq_len: int, expansion: int = 2, dropout: float = 0.1):
        super().__init__()
        hidden = seq_len * expansion
        self.mlp = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, seq_len),
        )

    def forward(self, x):
        return x + self.mlp(x)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in

        assert hasattr(configs, 'wavelet_levels') and len(configs.wavelet_levels) > 0
        assert hasattr(configs, 'wavelet_basis') and len(configs.wavelet_basis) > 0
        self.wavelet_levels = list(configs.wavelet_levels)
        self.wavelet_basis = list(configs.wavelet_basis)
        self.num_levels = len(self.wavelet_levels)
        self.num_basis = len(self.wavelet_basis)

        self.encoder_grid = nn.ModuleList([
            Encoder(
                enc_in=configs.enc_in,
                seq_len=configs.seq_len,
                level=level,
                wavelet=basis,
                dropout=configs.dropout,
                individual=configs.individual_factor,
                mode=configs.mode,
            )
            for basis in self.wavelet_basis
            for level in self.wavelet_levels
        ])

        heads = getattr(configs, 'attn_heads', 4)
        attn_drop = getattr(configs, 'attn_dropout', 0.1)
        ffn_exp = getattr(configs, 'attn_ffn_expansion', 2)
        self.xattn_seasonal = CrossLevelBlock(
            self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp
        )
        self.xattn_trend = CrossLevelBlock(
            self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp
        )

        self.time_mlp_season = TimeMLP(self.seq_len, expansion=2, dropout=configs.dropout)
        self.time_mlp_trend = TimeMLP(self.seq_len, expansion=2, dropout=configs.dropout)

        gate_hidden = 64
        self.bl_gate_season = nn.Sequential(
            nn.Linear(2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, self.num_basis * self.num_levels),
        )
        self.bl_gate_trend = nn.Sequential(
            nn.Linear(2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, self.num_basis * self.num_levels),
        )

        # weak channel-wise attention
        ch_heads = getattr(configs, 'chatt_heads', 2)
        ch_drop = getattr(configs, 'chatt_dropout', 0.3)
        ch_ffn = getattr(configs, 'chatt_ffn_expansion', 1)
        use_chatt = getattr(configs, 'use_channel_attn', True)
        use_chatt_trend = getattr(configs, 'use_channel_attn_trend', False)

        if use_chatt:
            self.chatt_season = ChannelAttnBlock(
                num_channels=self.channels,
                seq_len=self.seq_len,
                num_heads=ch_heads,
                dropout=ch_drop,
                ffn_expansion=ch_ffn,
            )
        else:
            self.chatt_season = nn.Identity()

        if use_chatt_trend:
            self.chatt_trend = ChannelAttnBlock(
                num_channels=self.channels,
                seq_len=self.seq_len,
                num_heads=ch_heads,
                dropout=ch_drop,
                ffn_expansion=ch_ffn,
            )
        else:
            self.chatt_trend = nn.Identity()

        p_len = getattr(configs, 'patch_len', 16)
        p_stride = getattr(configs, 'patch_stride', 8)
        p_dim = getattr(configs, 'patch_d_model', 128)
        p_heads = getattr(configs, 'patch_heads', 4)
        p_layers = getattr(configs, 'patch_layers', 2)
        p_drop = getattr(configs, 'patch_dropout', 0.1)
        p_ffn = getattr(configs, 'patch_ffn_expansion', 2)
        self.season_head = PatchHead(
            pred_len=self.pred_len,
            patch_len=p_len,
            stride=p_stride,
            d_model=p_dim,
            n_heads=p_heads,
            depth=p_layers,
            dropout=p_drop,
            ffn_expansion=p_ffn,
        )

        trend_hidden = getattr(configs, 'trend_hidden', 0)
        trend_type = getattr(configs, 'trend_type', 'tcn')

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
                dropout=tcn_dropout,
            )

        self.dropout = nn.Dropout(p=configs.dropout)
        self.decomp = series_decomp(configs.kernel_size)
        self.revin = RevIN(configs.enc_in, affine=False, subtract_last=False)

    def _global_stats(self, x_norm):
        mu = x_norm.mean(dim=(1, 2))
        sigma = x_norm.std(dim=(1, 2)) + 1e-6
        return torch.stack([mu, sigma], dim=-1)

    def _build_bl_gates(self, feats, which: str = 'season'):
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
        assert C == self.channels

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
        gates_s = self._build_bl_gates(feats, which='season')
        gates_t = self._build_bl_gates(feats, which='trend')
        gates_s_bc = gates_s[:, None, :, :].repeat(1, C, 1, 1).reshape(
            B * C, 1, self.num_basis, self.num_levels
        )
        gates_t_bc = gates_t[:, None, :, :].repeat(1, C, 1, 1).reshape(
            B * C, 1, self.num_basis, self.num_levels
        )

        S = (S * gates_s_bc).sum(dim=(2, 3))
        T = (T * gates_t_bc).sum(dim=(2, 3))

        # weak channel-wise attention on S/T
        S = self.chatt_season(S)
        T = self.chatt_trend(T)

        S = self.time_mlp_season(S)
        T = self.time_mlp_trend(T)



        S_pred = self.season_head(S)
        T_pred = self.trend_head(T)

        Y_pred = self.dropout(S_pred + T_pred)

        out = Y_pred.view(B, C, self.pred_len).permute(0, 2, 1)
        out = self.revin(out, 'denorm')
        return out
