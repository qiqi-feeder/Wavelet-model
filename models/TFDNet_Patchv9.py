import torch
from torch import nn
from layers.Wavelet_Enc import WaveletEncoder as Encoder
from layers.RevIN import RevIN
import torch.nn.functional as F


# -------------------- helpers (保持 v4 原版) --------------------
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


# -------------------- 🆕 CDM: 通道决策器 + 倒置注意力 --------------------
class ChannelDecisionMaker(nn.Module):
    """
    CDM 模块：动态决定是否启用通道混合，以及混合的强度。

    结构：
    1. Decision Path: 分析输入数据的相关性，生成门控系数 alpha (0~1)。
    2. Mixing Path: 使用 Inverted Attention 进行全量的变量交互。
    3. Fusion: Out = Input + alpha * Mixed_Output

    效果：
    - 弱相关数据集 (ETTh1): alpha -> 0, 退化为 v4 原版 (Identity)。
    - 强相关数据集 (Traffic): alpha -> 1, 启用 Inverted Attention。
    """
    # 1. 修改 __init__，增加 name 参数
    def __init__(self, num_channels, seq_len, dropout=0.1, num_heads=8, name="CDM"):
        super().__init__()
        self.name = name # 保存分支名称 (Seasonal/Trend)
        self.print_count = 0 # 打印计数器

        # === 1. Inverted Attention (混合路径) ===
        # 将时间长度 L 视为特征维度 (embed_dim)，在 Channel 维度做 Attention
        self.norm = nn.LayerNorm(seq_len)
        self.attn = nn.MultiheadAttention(
            embed_dim=seq_len,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

        # === 2. Decision Maker (决策路径) ===
        # 输入: [B, C, L] -> 压缩时间 -> [B, C] -> MLP -> [B, 1, 1]
        # 判断当前 Batch 数据的整体相关性强度
        decision_dim = max(num_channels // 4, 8)
        self.decision_net = nn.Sequential(
            nn.Linear(num_channels, decision_dim),
            nn.ReLU(),
            nn.Linear(decision_dim, num_channels),  # 为每个通道独立决策
            nn.Sigmoid()  # 输出 0~1 的门控权重
        )

    def forward(self, x, B, C):
        # x: [B*C, L]

        # 1. 还原维度: [B, C, L]
        x_in = x.view(B, C, -1)

        # --- Decision Phase (决策) ---
        # 计算全局特征: [B, C, L] -> mean -> [B, C]
        global_feat = x_in.mean(dim=-1)
        # 生成混合分数 alpha: [B, C] -> [B, C, 1]
        # alpha 越大，说明该样本的该变量越依赖其他变量
        alpha = self.decision_net(global_feat).unsqueeze(-1)

        # 🔥🔥🔥 新增：打印 Alpha 趋势 (每 100 个 Batch 打印一次) 🔥🔥🔥
        if self.training:
            self.print_count += 1
            if self.print_count % 100 == 0:  # 这里可以修改频率，比如 50 或 200
                with torch.no_grad():
                    avg_a = alpha.mean().item()
                    min_a = alpha.min().item()
                    max_a = alpha.max().item()
                    print(
                        f"\n[DEBUG Step {self.print_count}] {self.name} Alpha | Avg: {avg_a:.4f} | Min: {min_a:.4f} | Max: {max_a:.4f}")
        # 🔥🔥🔥 结束 🔥🔥🔥

        # --- Mixing Phase (倒置注意力) ---
        # Query=Key=Value = x_in
        # Attention 作用在 dim=1 (Channel) 上
        attn_out, _ = self.attn(x_in, x_in, x_in)
        attn_out = self.dropout(attn_out)

        # --- Adaptive Fusion (自适应融合) ---
        # 如果 alpha 近似 0，则只保留 x_in (v4 原版逻辑)
        # 如果 alpha 近似 1，则加入 Attention 结果
        out = x_in + alpha * attn_out

        # Norm
        out = self.norm(out)

        # 还原形状: [B, C, L] -> [B*C, L]
        return out.view(B * C, -1)


# -------------------- cross-(basis×level) attention (v4 原版) --------------------
class CrossLevelBlock(nn.Module):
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
        tokens = x_bl.permute(0, 2, 3, 1).contiguous().view(Bc, Bn * Ln, L)
        attn_out, _ = self.mha(tokens, tokens, tokens)
        tokens = self.ln1(tokens + self.dropout(attn_out))
        ffn_out = self.ffn(tokens)
        tokens = self.ln2(tokens + self.dropout(ffn_out))
        x_bl = tokens.view(Bc, Bn, Ln, L).permute(0, 3, 1, 2).contiguous()
        return x_bl


# -------------------- Patch-MLP Head (v4 原版) --------------------
class PatchHead(nn.Module):
    def __init__(self, pred_len: int, patch_len: int = 16, stride: int = 8,
                 d_model: int = 128, n_heads: int = 4, depth: int = 2,
                 dropout: float = 0.1, ffn_expansion: int = 2):
        super().__init__()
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
                    nn.Dropout(dropout)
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
        tokens = torch.cat(tokens, dim=1)

        h = self.proj_in(tokens)
        for block in self.mlp_blocks:
            h = h + block(h)
        h = self.drop(h)

        self._build_head_if_needed(num_patches, x_seq.device)
        out = self.head(h.reshape(Bc, -1))
        return out


# -------------------- Trend Heads (v4 原版) --------------------
class DLinearHead(nn.Module):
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
        out = self.conv1(x)[..., :L]
        out = F.gelu(out)
        out = self.dropout(out)
        out = self.conv2(out)[..., :L]
        out = F.gelu(out)
        out = self.dropout(out)
        res = x if self.downsample is None else self.downsample(x)
        return out + res[..., :L]


class TrendTCNHead(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int = 32, kernel_size: int = 3, num_layers: int = 4,
                 dropout: float = 0.2):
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
        x = x_seq.unsqueeze(1)
        x = self.tcn(x)
        x = self.proj(x).squeeze(1)
        return self.head(x)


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
    """
    TFDNet_Patchv10: The CDM (Channel Decision Maker) Enhanced Model.

    Innovations:
    1. Retains the robust Multi-scale Wavelet Encoder & Static Gating from v4.
    2. Introduces 'ChannelDecisionMaker' (CDM) before the heads.
       - Automatically detects dataset correlation (Soft Gating).
       - Applies 'Inverted Attention' only when necessary.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in

        # Encoders grid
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
                mode=configs.mode
            )
            for basis in self.wavelet_basis
            for level in self.wavelet_levels
        ])

        # Cross-Level Attention
        heads = getattr(configs, 'attn_heads', 4)
        attn_drop = getattr(configs, 'attn_dropout', 0.1)
        ffn_exp = getattr(configs, 'attn_ffn_expansion', 2)
        self.xattn_seasonal = CrossLevelBlock(self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp)
        self.xattn_trend = CrossLevelBlock(self.seq_len, num_heads=heads, dropout=attn_drop, ffn_expansion=ffn_exp)

        # Time MLP
        self.time_mlp_season = TimeMLP(self.seq_len, expansion=2, dropout=configs.dropout)
        self.time_mlp_trend = TimeMLP(self.seq_len, expansion=2, dropout=configs.dropout)

        # 🆕 CDM (Channel Decision Maker)
        # 默认开启 CDM，它会自己决定是否混合。
        # 如果你想强制关闭，可以加一个 config 参数控制，但 CDM 本身兼容性很好。
        cdm_dropout = getattr(configs, 'cdm_dropout', 0.1)
        # 为 Seasonal 和 Trend 分支分别配备 CDM
        self.cdm_season = ChannelDecisionMaker(configs.enc_in, self.seq_len, dropout=cdm_dropout, num_heads=8, name="CDM-Seasonal")
        self.cdm_trend = ChannelDecisionMaker(configs.enc_in, self.seq_len, dropout=cdm_dropout, num_heads=8,name="CDM-Trend")

        # Static Gating (v4)
        gate_hidden = 64
        self.bl_gate_season = nn.Sequential(
            nn.Linear(2, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, self.num_basis * self.num_levels)
        )
        self.bl_gate_trend = nn.Sequential(
            nn.Linear(2, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, self.num_basis * self.num_levels)
        )

        # Heads
        p_len = getattr(configs, 'patch_len', 16)
        p_stride = getattr(configs, 'patch_stride', 8)
        p_dim = getattr(configs, 'patch_d_model', 128)
        p_heads = getattr(configs, 'patch_heads', 4)
        p_layers = getattr(configs, 'patch_layers', 2)
        p_drop = getattr(configs, 'patch_dropout', 0.1)
        p_ffn = getattr(configs, 'patch_ffn_expansion', 2)
        self.season_head = PatchHead(
            pred_len=self.pred_len,
            patch_len=p_len, stride=p_stride,
            d_model=p_dim, n_heads=p_heads, depth=p_layers,
            dropout=p_drop, ffn_expansion=p_ffn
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
                dropout=tcn_dropout
            )

        self.dropout = nn.Dropout(p=configs.dropout)
        self.decomp = series_decomp(configs.kernel_size)
        self.revin = RevIN(configs.enc_in, affine=False, subtract_last=False)

    def _global_stats(self, x_norm):
        mu = x_norm.mean(dim=(1, 2))
        sigma = x_norm.std(dim=(1, 2)) + 1e-6
        return torch.stack([mu, sigma], dim=-1)

    def _build_bl_gates(self, feats, which='season'):
        logits = self.bl_gate_season(feats) if which == 'season' else self.bl_gate_trend(feats)
        logits = logits.view(-1, self.num_basis, self.num_levels)
        gates = torch.softmax(logits.view(logits.shape[0], -1), dim=-1).view(logits.shape[0], self.num_basis,
                                                                             self.num_levels)
        return gates

    def forward(self, x_enc):
        B, L, C = x_enc.shape
        x_norm = self.revin(x_enc, 'norm')

        # Decomp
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

        gates_s_bc = gates_s[:, None, :, :].repeat(1, C, 1, 1).reshape(B * C, 1, self.num_basis, self.num_levels)
        gates_t_bc = gates_t[:, None, :, :].repeat(1, C, 1, 1).reshape(B * C, 1, self.num_basis, self.num_levels)

        S = (S * gates_s_bc).sum(dim=(2, 3))
        T = (T * gates_t_bc).sum(dim=(2, 3))

        # Time Mixing
        S = self.time_mlp_season(S)
        T = self.time_mlp_trend(T)

        # 🆕 CDM (Adaptive Channel Mixing)
        # 在进入 Head 之前，让模型根据相关性强度自己决定是否混合
        S = self.cdm_season(S, B, C)
        T = self.cdm_trend(T, B, C)

        # Heads
        S_pred = self.season_head(S)
        T_pred = self.trend_head(T)

        Y_pred = self.dropout(S_pred + T_pred)
        out = Y_pred.view(B, C, self.pred_len).permute(0, 2, 1)
        out = self.revin(out, 'denorm')
        return out