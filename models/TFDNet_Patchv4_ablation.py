import torch
from torch import nn
import torch.nn.functional as F
from layers.Wavelet_Enc import WaveletEncoder as Encoder
from layers.RevIN import RevIN


# -------------------- helpers --------------------
class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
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
    def __init__(self, seq_len: int, num_heads: int = 4, dropout: float = 0.1, ffn_expansion: int = 2):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=seq_len, num_heads=num_heads,
            dropout=dropout, batch_first=True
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
        tokens = x_bl.permute(0, 2, 3, 1).contiguous().view(Bc, Bn * Ln, L)
        attn_out, _ = self.mha(tokens, tokens, tokens)
        tokens = self.ln1(tokens + self.dropout(attn_out))
        ffn_out = self.ffn(tokens)
        tokens = self.ln2(tokens + self.dropout(ffn_out))
        x_bl = tokens.view(Bc, Bn, Ln, L).permute(0, 3, 1, 2).contiguous()
        return x_bl


# -------------------- Patch MLP Head --------------------
class PatchHead(nn.Module):
    def __init__(self, pred_len: int, patch_len: int = 16, stride: int = 8,
                 d_model: int = 128, depth: int = 2,
                 dropout: float = 0.1, ffn_expansion: int = 2):
        super().__init__()
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.depth = depth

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
                    nn.Dropout(dropout)
                )
            )
        self.mlp_blocks = nn.ModuleList(blocks)
        self.drop = nn.Dropout(dropout)
        self.head = None

        # head: lazy init, depends on num_patches

    def _build_head_if_needed(self, num_patches: int, device):
        if self.head is None:
            self.head = nn.Linear(num_patches * self.d_model, self.pred_len).to(device)

    def forward(self, x_seq):
        Bc, L = x_seq.shape
        if L < self.patch_len:
            x_seq = torch.nn.functional.pad(x_seq, (0, self.patch_len - L))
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
        return self.head(h.reshape(Bc, -1))


# -------------------- DLinear & TCN Heads --------------------
class DLinearHead(nn.Module):
    def __init__(self, seq_len: int, pred_len: int):
        super().__init__()
        self.model = nn.Linear(seq_len, pred_len)

    def forward(self, x_seq):
        return self.model(x_seq)


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        L = x.size(2)
        out = self.conv1(x)[..., :L]
        out = F.gelu(out)
        out = self.dropout(out)
        out = self.conv2(out)[..., :L]
        out = F.gelu(out)
        out = self.dropout(out)
        res = x if self.downsample is None else self.downsample(x)
        if res.size(2) != L:
            res = res[..., :L]
        return out + res


class TrendTCNHead(nn.Module):
    def __init__(self, seq_len: int, pred_len: int,
                 channels: int = 32, kernel_size: int = 3,
                 num_layers: int = 4, dropout: float = 0.2):
        super().__init__()
        layers = []
        in_ch = 1
        for i in range(num_layers):
            dilation = 2 ** i
            layers.append(TemporalBlock(in_ch, channels, kernel_size, dilation, dropout))
            in_ch = channels
        self.tcn = nn.Sequential(*layers)
        self.proj = nn.Conv1d(in_ch, 1, kernel_size=1)
        self.head = nn.Linear(seq_len, pred_len)

    def forward(self, x_seq):
        x = x_seq.unsqueeze(1)   # [B*C, 1, L]
        x = self.tcn(x)          # [B*C, C, L]
        x = self.proj(x)         # [B*C, 1, L]
        x = x.squeeze(1)         # [B*C, L]
        return self.head(x)      # [B*C, pred_len]


# -------------------- Global Time MLP --------------------
class TimeMLP(nn.Module):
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
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in

        # ---- CONFIG SWITCHES ----
        self.use_trend_wavelet = getattr(configs, "use_trend_wavelet", False)
        self.use_trend_time_mlp = getattr(configs, "use_trend_time_mlp", False)
        self.use_season_xattn = getattr(configs, "use_season_xattn", True)
        self.use_season_gate = getattr(configs, "use_season_gate", True)
        self.use_season_time_mlp = getattr(configs, "use_season_time_mlp", True)
        self.season_head_type = getattr(configs, "season_head_type", "patch")
        self.trend_head_type = getattr(configs, "trend_head_type", "tcn")

        # wavelet config
        assert hasattr(configs, 'wavelet_levels') and len(configs.wavelet_levels) > 0
        assert hasattr(configs, 'wavelet_basis') and len(configs.wavelet_basis) > 0
        self.wavelet_levels = list(configs.wavelet_levels)
        self.wavelet_basis = list(configs.wavelet_basis)
        self.num_levels = len(self.wavelet_levels)
        self.num_basis = len(self.wavelet_basis)

        # encoder grid
        self.encoder_grid = nn.ModuleList([
            Encoder(
                enc_in=configs.enc_in,
                seq_len=configs.seq_len,
                level=level,
                wavelet=basis,
                dropout=configs.dropout,
                individual=configs.individual_factor,
                mode=configs.mode
            )
            for basis in self.wavelet_basis
            for level in self.wavelet_levels
        ])

        # seasonal cross-attn
        heads = getattr(configs, 'attn_heads', 4)
        attn_drop = getattr(configs, 'attn_dropout', 0.1)
        ffn_exp = getattr(configs, 'attn_ffn_expansion', 2)

        if self.use_season_xattn:
            self.xattn_seasonal = CrossLevelBlock(
                self.seq_len, num_heads=heads,
                dropout=attn_drop, ffn_expansion=ffn_exp
            )

        if self.use_season_gate:
            gate_hidden = 64
            self.bl_gate_season = nn.Sequential(
                nn.Linear(2, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, self.num_basis * self.num_levels)
            )

        if self.use_season_time_mlp:
            self.time_mlp_season = TimeMLP(self.seq_len, expansion=2, dropout=configs.dropout)

        # trend TimeMLP（仅在需要时使用）
        if self.use_trend_time_mlp:
            self.time_mlp_trend = TimeMLP(self.seq_len, expansion=2, dropout=configs.dropout)

        # Heads
        if self.season_head_type == "patch":
            p_len = getattr(configs, 'patch_len', 16)
            p_stride = getattr(configs, 'patch_stride', 8)
            p_dim = getattr(configs, 'patch_d_model', 128)
            p_layers = getattr(configs, 'patch_layers', 2)
            p_drop = getattr(configs, 'patch_dropout', 0.1)
            p_ffn = getattr(configs, 'patch_ffn_expansion', 2)
            self.season_head = PatchHead(
                self.pred_len, p_len, p_stride,
                p_dim, p_layers, p_drop, p_ffn
            )
        else:
            self.season_head = DLinearHead(self.seq_len, self.pred_len)

        if self.trend_head_type == "tcn":
            self.trend_head = TrendTCNHead(self.seq_len, self.pred_len)
        else:
            self.trend_head = DLinearHead(self.seq_len, self.pred_len)

        self.dropout = nn.Dropout(p=configs.dropout)
        self.decomp = series_decomp(configs.kernel_size)
        self.revin = RevIN(configs.enc_in, affine=False, subtract_last=False)

    # ---- forward ----
    def forward(self, x_enc):
        # x_enc: [B, L, C]
        B, L, C = x_enc.shape
        x_norm = self.revin(x_enc, "norm")

        # decomposition
        seasonal_init, trend_init = self.decomp(x_norm)
        seasonal_bc = seasonal_init.permute(0, 2, 1).reshape(B * C, L)
        trend_bc = trend_init.permute(0, 2, 1).reshape(B * C, L)

        # ========== Seasonal: Wavelet grid ==========
        S = seasonal_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)
        # Trend wavelet grid only if enabled
        T_grid = None
        if self.use_trend_wavelet:
            T_grid = trend_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)

        idx = 0
        for b in range(self.num_basis):
            for l in range(self.num_levels):
                # Encoder always returns (s_out, t_out)
                s_out, t_out = self.encoder_grid[idx](seasonal_bc, trend_bc)  # [B*C, L] each
                S[:, :, b, l] = s_out
                if self.use_trend_wavelet:
                    T_grid[:, :, b, l] = t_out
                idx += 1

        # Seasonal x-attn
        if self.use_season_xattn:
            S = self.xattn_seasonal(S)

        # Seasonal gate / mean
        if self.use_season_gate:
            feats = torch.stack(
                [x_norm.mean(dim=(1, 2)), x_norm.std(dim=(1, 2)) + 1e-6], dim=-1
            )  # [B, 2]
            gates_s = self.bl_gate_season(feats).view(-1, self.num_basis, self.num_levels)
            gates_s_bc = gates_s[:, None, :, :].repeat(1, C, 1, 1).reshape(
                B * C, 1, self.num_basis, self.num_levels
            )
            S = (S * gates_s_bc).sum(dim=(2, 3))
        else:
            S = S.mean(dim=(2, 3))

        # Seasonal TimeMLP
        if self.use_season_time_mlp:
            S = self.time_mlp_season(S)

        S_pred = self.season_head(S)  # [B*C, pred_len]

        # ========== Trend branch ==========
        if self.use_trend_wavelet:
            # 简单：对 basis×level 直接平均（无 xattn/gate）
            T = T_grid.mean(dim=(2, 3))  # [B*C, L]
        else:
            T = trend_bc  # [B*C, L]

        if self.use_trend_time_mlp:
            T = self.time_mlp_trend(T)

        T_pred = self.trend_head(T)  # [B*C, pred_len]

        # fuse & RevIN
        Y_pred = self.dropout(S_pred + T_pred)
        out = Y_pred.view(B, C, self.pred_len).permute(0, 2, 1)
        out = self.revin(out, "denorm")
        return out
