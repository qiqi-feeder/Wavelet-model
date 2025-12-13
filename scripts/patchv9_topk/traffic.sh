#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

# ===== Dataset & Model =====
root_path=./dataset/traffic
data=traffic
seq_len=96
model_file=TFDNet_Patchv9_topk   # 换成你当前用的模型文件名即可，例如 TFDNet_Patchv9

# ===== Wavelet config =====
wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

# ===== Patch head config =====
patch_len=16
patch_stride=8
patch_d_model=128
patch_heads=4
patch_layers=2
patch_dropout=0.1
patch_ffn_expansion=2

# ===== Data & Training config =====
# Traffic 数据集维度通常是 862 维
enc_in=862
batch_size=32        # traffic 维度大，batch 可以适当小一点
train_epochs=100
patience=10
learning_rate=5e-4
dropout=0.05
itr=1

for pred_len in 96 192 336 720
#for pred_len in 336
do
  model_id=${data}_PatchV4_${seq_len}_${pred_len}
  log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

  python -u run_longExp.py \
    --is_training 1 \
    --root_path $root_path \
    --data_path traffic.csv \
    --model_id $model_id \
    --model $model_file \
    --data $data \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in $enc_in \
    --des "PatchV4_Traffic" \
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
    --trend_type tcn \
    --trend_tcn_channels 32 \
    --trend_tcn_layers 4 \
    --trend_tcn_kernel 3 \
    --trend_tcn_dropout 0.2 \
    --use_trend_cdm 0 \
    > logs/LongForecasting/$log_name
done
