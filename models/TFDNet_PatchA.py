import torch
from torch import nn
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
            nn.Linear(seq_len * ffn_expansion, seq_len),
        )
        self.ln2 = nn.LayerNorm(seq_len)

    def forward(self, x_bl):
        # x_bl: [B*C, L, Bn, Ln]
        Bc, L, Bn, Ln = x_bl.shape
        # → [B*C, Bn*Ln, L]
        tokens = x_bl.permute(0, 2, 3, 1).contiguous().view(Bc, Bn * Ln, L)
        attn_out, _ = self.mha(tokens, tokens, tokens)
        tokens = self.ln1(tokens + self.dropout(attn_out))
        ffn_out = self.ffn(tokens)
        tokens = self.ln2(tokens + self.dropout(ffn_out))
        # → [B*C, L, Bn, Ln]
        x_bl = tokens.view(Bc, Bn, Ln, L).permute(0, 3, 1, 2).contiguous()
        return x_bl


# -------------------- Patch Head (time-domain tokenization) --------------------
class PatchHead(nn.Module):
    """
    Time-axis patching head inspired by Fredformer:
      1) Unfold sequence into overlapping patches (patch_len, stride)
      2) Linear project each patch to d_model
      3) Transformer encoder over patch tokens
      4) Flatten (tokens) and map to pred_len

    Input:  [B*C, L]
    Output: [B*C, pred_len]
    """
    def __init__(
        self,
        pred_len: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        n_heads: int = 4,
        depth: int = 2,
        dropout: float = 0.1,
        ffn_expansion: int = 2,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * ffn_expansion,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.proj_in = nn.Linear(patch_len, d_model)
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.drop = nn.Dropout(dropout)
        self.head = None  # lazily build once we know num_patches

    def _build_head_if_needed(self, num_patches: int, device):
        if self.head is None:
            d_model = self.enc.layers[0].linear2.out_features
            self.head = nn.Linear(num_patches * d_model, self.pred_len).to(device)

    def forward(self, x_seq):
        # x_seq: [B*C, L]
        Bc, L = x_seq.shape
        if L < self.patch_len:
            pad_len = self.patch_len - L
            x_seq = torch.nn.functional.pad(x_seq, (0, pad_len))
            L = x_seq.shape[1]

        # compute number of patches
        num_patches = 1 + (L - self.patch_len) // self.stride

        # 手动切 patch: [B*C, num_patches, patch_len]
        tokens = []
        for i in range(num_patches):
            s = i * self.stride
            e = s + self.patch_len
            tokens.append(x_seq[:, s:e].unsqueeze(1))
        tokens = torch.cat(tokens, dim=1)

        # project & transformer
        h = self.proj_in(tokens)  # [B*C, P, d_model]
        h = self.enc(h)           # [B*C, P, d_model]
        h = self.drop(h)

        # flatten all tokens → pred_len
        self._build_head_if_needed(num_patches, x_seq.device)
        out = self.head(h.reshape(Bc, -1))  # [B*C, pred_len]
        return out


# -------------------- Trend DLinear Head --------------------
class DLinearTrend(nn.Module):
    """
    Very light DLinear-style head for trend:
      Input:  [B*C, L]
      Output: [B*C, pred_len]
    """
    def __init__(self, seq_len: int, pred_len: int):
        super().__init__()
        self.linear = nn.Linear(seq_len, pred_len)

    def forward(self, x_seq):
        # x_seq: [B*C, L]
        return self.linear(x_seq)


# -------------------- Model --------------------
class Model(nn.Module):
    """
    AutoWavelet + Cross-Level Attn + Patch Head (seasonal) + DLinear (trend)

    数据流：
      1) RevIN 归一化
      2) moving_avg 分解：x = seasonal + trend
      3) 对 seasonal / trend 分别送入 encoder_grid（不同 wavelet 基 + level）
      4) 每个(basis, level) 得到 seasonal / trend 表示 → 形成 [B*C, L, Bn, Ln]
      5) 分别做 CrossLevelBlock（在 basis×level 网格上注意力）
      6) 用 gate 生成 basis×level 权重，对 seasonal / trend 做加权求和：
         得到 seasonal_seq / trend_seq: [B*C, L]
      7) seasonal_seq → PatchHead → seasonal_pred: [B*C, pred_len]
         trend_seq    → DLinearTrend → trend_pred: [B*C, pred_len]
      8) y_pred = seasonal_pred + trend_pred
      9) reshape 回 [B, pred_len, C]，再 RevIN denorm
    """
    def __init__(self, configs):
        super().__init__()
        # basics
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in

        # wavelet candidates
        assert hasattr(configs, "wavelet_levels") and len(configs.wavelet_levels) > 0
        assert hasattr(configs, "wavelet_basis") and len(configs.wavelet_basis) > 0
        self.wavelet_levels = list(configs.wavelet_levels)
        self.wavelet_basis = list(configs.wavelet_basis)
        self.num_levels = len(self.wavelet_levels)
        self.num_basis = len(self.wavelet_basis)

        # encoders grid: basis x level
        self.encoder_grid = nn.ModuleList(
            [
                Encoder(
                    enc_in=configs.enc_in,
                    seq_len=configs.seq_len,
                    level=level,
                    wavelet=basis,
                    dropout=configs.dropout,
                    individual=configs.individual_factor,
                    mode=configs.mode,  # 'add'
                )
                for basis in self.wavelet_basis
                for level in self.wavelet_levels
            ]
        )

        # cross-level attention（seasonal / trend 各一套）
        heads = getattr(configs, "attn_heads", 4)
        attn_drop = getattr(configs, "attn_dropout", 0.1)
        ffn_exp = getattr(configs, "attn_ffn_expansion", 2)
        self.xattn_seasonal = CrossLevelBlock(
            self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp
        )
        self.xattn_trend = CrossLevelBlock(
            self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp
        )

        # gate over basis×level (shared per sample)
        gate_hidden = 64
        self.bl_gate = nn.Sequential(
            nn.Linear(2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, self.num_basis * self.num_levels),
        )

        # Patch head (只给 seasonal 用)
        p_len = getattr(configs, "patch_len", 16)
        p_stride = getattr(configs, "patch_stride", 8)
        p_dim = getattr(configs, "patch_d_model", 128)
        p_heads = getattr(configs, "patch_heads", 4)
        p_depth = getattr(configs, "patch_layers", 2)
        p_drop = getattr(configs, "patch_dropout", 0.1)
        p_ffn = getattr(configs, "patch_ffn_expansion", 2)
        self.patch_head = PatchHead(
            pred_len=self.pred_len,
            patch_len=p_len,
            stride=p_stride,
            d_model=p_dim,
            n_heads=p_heads,
            depth=p_depth,
            dropout=p_drop,
            ffn_expansion=p_ffn,
        )

        # Trend DLinear head
        self.trend_head = DLinearTrend(seq_len=self.seq_len, pred_len=self.pred_len)

        # norm & decomposition & RevIN
        self.dropout = nn.Dropout(p=configs.dropout)
        self.decomp = series_decomp(configs.kernel_size)
        self.revin = RevIN(configs.enc_in, affine=False, subtract_last=False)

    # ---- gating helpers ----
    def _global_stats(self, x_norm):
        # x_norm: [B, L, C]
        mu = x_norm.mean(dim=(1, 2))
        sigma = x_norm.std(dim=(1, 2)) + 1e-6
        return torch.stack([mu, sigma], dim=-1)  # [B, 2]

    def _build_bl_gates(self, x_norm):
        feats = self._global_stats(x_norm)  # [B, 2]
        logits = self.bl_gate(feats)        # [B, Bn*Ln]
        logits = logits.view(-1, self.num_basis, self.num_levels)  # [B, Bn, Ln]
        gates_flat = torch.softmax(logits.view(logits.shape[0], -1), dim=-1)
        gates = gates_flat.view(logits.shape[0], self.num_basis, self.num_levels)
        return gates  # [B, Bn, Ln]

    def forward(self, x_enc):
        # x_enc: [B, L, C]
        B, L, C = x_enc.shape

        # 1) RevIN norm
        x_norm = self.revin(x_enc, "norm")

        # 2) Decomposition: seasonal + trend
        seasonal_init, trend_init = self.decomp(x_norm)  # [B, L, C]

        # 3) reshape to [B*C, L]
        seasonal_bc = seasonal_init.permute(0, 2, 1).reshape(B * C, L)
        trend_bc = trend_init.permute(0, 2, 1).reshape(B * C, L)

        # 4) encoder grid：对每个 (basis, level) 编码
        out_seasonal = seasonal_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)
        out_trend = trend_bc.new_zeros(B * C, L, self.num_basis, self.num_levels)
        idx = 0
        for b in range(self.num_basis):
            for l in range(self.num_levels):
                s_out, t_out = self.encoder_grid[idx](seasonal_bc, trend_bc)  # [B*C, L]
                out_seasonal[:, :, b, l] = s_out
                out_trend[:, :, b, l] = t_out
                idx += 1

        # 5) Cross-Level Attention（在 basis×level 网格上做注意力）
        out_seasonal = self.xattn_seasonal(out_seasonal)  # [B*C, L, Bn, Ln]
        out_trend = self.xattn_trend(out_trend)           # [B*C, L, Bn, Ln]

        # 6) gate：生成 basis×level 权重
        gates_bl = self._build_bl_gates(x_norm)  # [B, Bn, Ln]
        gates_bl_bc = (
            gates_bl[:, None, :, :]
            .repeat(1, C, 1, 1)
            .reshape(B * C, 1, self.num_basis, self.num_levels)
        )

        # 7) 对 basis×level 做加权求和 → [B*C, L]
        seasonal_seq = (out_seasonal * gates_bl_bc).sum(dim=(2, 3))
        trend_seq = (out_trend * gates_bl_bc).sum(dim=(2, 3))

        # 8) seasonal → PatchHead，trend → DLinear
        seasonal_pred = self.patch_head(seasonal_seq)      # [B*C, pred_len]
        trend_pred = self.trend_head(trend_seq)            # [B*C, pred_len]

        out = seasonal_pred + trend_pred                   # [B*C, pred_len]
        out = self.dropout(out)

        # 9) reshape 回 [B, pred_len, C]
        out = out.view(B, C, self.pred_len).permute(0, 2, 1)

        # 10) RevIN denorm
        out = self.revin(out, "denorm")
        return out
