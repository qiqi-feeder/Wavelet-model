#!/bin/bash
set -e

# ========= 基础路径 =========
mkdir -p ./logs/LongForecasting

root_path=./dataset/ETT-small
data=ETTh1
seq_len=96
model_file=TFDNet_PatchA      # ← 当前版本模型名

# ========= Wavelet 参数 =========
wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

# ========= Patch 参数 =========
patch_len=16
patch_stride=8
patch_d_model=128
patch_heads=4
patch_layers=2
patch_dropout=0.1
patch_ffn_expansion=2
patch_use_pos=1           # patch-level Transformer 是否使用 pos encoding

# ========= 基本参数 =========
enc_in=7
batch_size=128
train_epochs=80
patience=20
learning_rate=5e-05
dropout=0.05
itr=1

# ========= 训练四个预测长度 =========
for pred_len in 96 192 336 720
do
  model_id=${data}_AW_SP_PatchA_${seq_len}_${pred_len}

  log_name=${data}_${model_file}_AW_SP_PatchA_sl${seq_len}_pl${pred_len}.log

  echo ">>> Training: $model_id"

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
    --des "AW_SP_PatchA" \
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
    --patch_use_pos $patch_use_pos \
    > logs/LongForecasting/$log_name

done
