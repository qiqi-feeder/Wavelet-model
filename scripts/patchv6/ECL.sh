#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

# -------------------- 路径配置 --------------------
# 请确保 dataset/electricity 目录下有 electricity.csv
root_path=./dataset/electricity
data_path=electricity.csv
data=custom      # 指定为 custom
enc_in=321       # ECL 数据集的变量数

# -------------------- 模型配置 --------------------
seq_len=96      # 保持长窗口以提升精度
model_file=TFDNet_Patchv6

# 小波参数
wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3" # 减少一层 level 以节省显存 (原为 1 2 3 4)

# Patch & Head 参数 (针对 4060 优化)
patch_len=16
patch_stride=8
patch_d_model=64   # [重要] 从 128 降为 64，否则 8GB 显存装不下
patch_heads=4
patch_layers=2
patch_dropout=0.1
patch_ffn_expansion=2

# 🆕 Channel Attention 参数 (v6新增)
# ECL有321个变量，Channel Attention预期带来显著提升
# 但需要控制参数量以适应显存
channel_d_model=32  # 降低以适应大规模变量
channel_heads=4
channel_dropout=0.1

# 趋势分支参数
trend_type=tcn
trend_tcn_channels=32
trend_tcn_layers=4
trend_tcn_kernel=3
trend_tcn_dropout=0.2

# -------------------- 训练参数 --------------------
# [关键] 显存优化：Batch Size 必须极小
batch_size=8
train_epochs=20  # 数据集较大，epoch 可以适当减少
patience=5
learning_rate=0.0005
dropout=0.1
itr=1

for pred_len in 96 192 336 720
do
  model_id=ECL_PatchV6_${seq_len}_${pred_len}
  log_name=ECL_${model_file}_${seq_len}_${pred_len}.log

  echo "Training ${model_id} with Channel Mixing (Low VRAM Mode)..."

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
    --des "PatchV6_ChannelMixing_LowVRAM" \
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