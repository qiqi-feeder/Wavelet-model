#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

root_path=./dataset/ETT-small
data=ETTh1
seq_len=96
model_file=TFDNet_Patchv7

# Wavelet 保持不变
wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

# --- PatchV7 参数 (回调至 V4 设定) ---
# 确保短周期能力不丢失
patch_len=16
patch_stride=8
patch_d_model=128      # 回调至 128 (V4设定)，不要用 512
patch_heads=4
patch_layers=2         # 回调至 2 (V4设定)，不过深，防止过拟合
patch_dropout=0.1      # 保持基础 Dropout
patch_ffn_expansion=2

enc_in=7
batch_size=64
train_epochs=40
patience=10
learning_rate=1e-3
dropout=0.1            # 保持 0.1 以兼顾长周期正则化
itr=1

for pred_len in 96 192 336 720
do
  model_id=${data}_PatchV7_${seq_len}_${pred_len}
  log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

  python -u run_longExp.py \
    --is_training 1 \
    --root_path $root_path \
    --data_path ETTh1.csv \
    --model_id $model_id \
    --model $model_file \
    --data $data \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in $enc_in \
    --des "PatchV7_LocalGlobal_DLinear" \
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
    --trend_type linear \
    > logs/LongForecasting/$log_name
done