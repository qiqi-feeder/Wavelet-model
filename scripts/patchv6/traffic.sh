#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

# -------------------- 路径配置 --------------------
root_path=./dataset/traffic
data_path=traffic.csv
data=custom
enc_in=862       # Traffic 数据集的变量数 (显存杀手)

# -------------------- 模型配置 --------------------
seq_len=96
model_file=TFDNet_Patchv6

wavelet_basis="db4 coif5" # 减少一个小波基以节省显存 (原为 db4 coif5 sym6)
wavelet_levels="1 2 3"

# Patch & Head 参数 (针对 4060 极限压缩)
patch_len=16
patch_stride=8
patch_d_model=32   # [极限] 降至 32，优先保证能跑起来
patch_heads=2      # 对应 d_model 减小
patch_layers=2
patch_dropout=0.1
patch_ffn_expansion=2

# 🆕 Channel Attention 参数 (v6新增)
# Traffic有862个变量，Channel Attention理论上收益最大
# 但必须极度压缩参数以适应显存
channel_d_model=16  # [极限] 最小配置
channel_heads=2
channel_dropout=0.1

# 趋势分支参数
trend_type=tcn
trend_tcn_channels=16 # [极限] 减少 TCN 通道数
trend_tcn_layers=3    # [极限] 减少层数
trend_tcn_kernel=3
trend_tcn_dropout=0.2

# -------------------- 训练参数 --------------------
batch_size=4      # [极限] Traffic 只能跑非常小的 Batch
train_epochs=15   # Traffic 很大，15个 epoch 通常足够收敛
patience=3
learning_rate=0.0005
dropout=0.1
itr=1

for pred_len in 96 192 336 720
do
  model_id=Traffic_PatchV6_${seq_len}_${pred_len}
  log_name=Traffic_${model_file}_${seq_len}_${pred_len}.log

  echo "Training ${model_id} with Channel Mixing (Ultra Low VRAM Mode)..."

  python -u run_longExp.py \
    --is_training 1 \
    --root_path $root_path \
    --data_path $data_path \
    --model_id $model_id \
    --model $model_file \
    --data $data \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in $enc_in \
    --des "PatchV6_ChannelMixing_UltraLimit" \
    --mode add \
    --kernel_size 25 \
    --batch_size $batch_size \
    --train_epochs $train_epochs \
    --patience $patience \
    --learning_rate $learning_rate \
    --dropout $dropout \
    --itr $itr \
    --wavelet_basis $wavelet_basis \
    --wavelet_levels $wavelet_levels \
    --patch_len $patch_len \
    --patch_stride $patch_stride \
    --patch_d_model $patch_d_model \
    --patch_heads $patch_heads \
    --patch_layers $patch_layers \
    --patch_dropout $patch_dropout \
    --patch_ffn_expansion $patch_ffn_expansion \
    --channel_d_model $channel_d_model \
    --channel_heads $channel_heads \
    --channel_dropout $channel_dropout \
    --trend_type $trend_type \
    --trend_tcn_channels $trend_tcn_channels \
    --trend_tcn_layers $trend_tcn_layers \
    --trend_tcn_kernel $trend_tcn_kernel \
    --trend_tcn_dropout $trend_tcn_dropout \
    > logs/LongForecasting/$log_name
done