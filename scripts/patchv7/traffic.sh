#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

# -------------------- 路径配置 --------------------
root_path=./dataset/traffic
data_path=traffic.csv
data=custom
enc_in=862

# -------------------- 模型配置 --------------------
seq_len=96
model_file=TFDNet_Patchv7

wavelet_basis="db4 coif5"
wavelet_levels="1 2 3"

# 🆕 Hierarchical Forecasting 参数 (v7新增)
use_hierarchical_season=1
hierarchical_coarse_ratio=4
hierarchical_channels=16  # 降低以适应显存
freq_loss_weight=0.1

# -------------------- 训练参数 --------------------
batch_size=4
train_epochs=15
patience=3
learning_rate=0.0005
dropout=0.1
itr=1

for pred_len in 96 192 336 720
do
  model_id=Traffic_PatchV7_${seq_len}_${pred_len}
  log_name=Traffic_${model_file}_${seq_len}_${pred_len}.log

  echo "Training ${model_id} with Hierarchical Forecasting + Freq Reg (Ultra Low VRAM)..."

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
    --des "PatchV7_Hierarchical_FreqReg_Limit" \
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
    --use_hierarchical_season $use_hierarchical_season \
    --hierarchical_coarse_ratio $hierarchical_coarse_ratio \
    --hierarchical_channels $hierarchical_channels \
    --freq_loss_weight $freq_loss_weight \
    --trend_type tcn \
    --trend_tcn_channels 16 \
    --trend_tcn_layers 3 \
    --trend_tcn_kernel 3 \
    --trend_tcn_dropout 0.2 \
    > logs/LongForecasting/$log_name
done
