#!/bin/bash
set -e

# ---------- logs ----------
mkdir -p ./logs/LongForecasting

# ---------- dataset & model ----------
root_path=./dataset/weather
data=custom
seq_len=96
model_file=TFDNet_Patchv2 # 放在 models/ 目录下

# ---------- AutoWavelet 搜索空间 ----------
wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

# ---------- PatchHead 超参（时间轴 patch 化） ----------
patch_len=16
patch_stride=8
patch_d_model=128
patch_heads=4
patch_layers=2
patch_dropout=0.10
patch_ffn_expansion=2

# ---------- 其他常用训练参数 ----------
mode="add"             # WaveletEncoder 仅实现了 add
enc_in=21              # Weather 常用通道数=21
individual_factor=$enc_in
batch_size=128
train_epochs=50
patience=10
learning_rate=0.00005
dropout=0.05
itr=1

for pred_len in 96 192 336 720
do
  model_id_name=${data}_AW_PatchHead_${seq_len}_${pred_len}
  log_file_name=${data}_${model_file}_${seq_len}_${pred_len}.log

  python -u run_longExp.py \
    --is_training 1 \
    --root_path $root_path \
    --data_path weather.csv \
    --model_id $model_id_name \
    --model $model_file \
    --data $data \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in $enc_in \
    --des 'AW_PatchHead' \
    --individual_factor $individual_factor \
    --mode $mode \
    --batch_size $batch_size \
    --train_epochs $train_epochs \
    --dropout $dropout \
    --patience $patience \
    --learning_rate $learning_rate \
    --itr $itr \
    --kernel_size 25 \
    --wavelet_basis $wavelet_basis \
    --wavelet_levels $wavelet_levels \
    --patch_len $patch_len \
    --patch_stride $patch_stride \
    --patch_d_model $patch_d_model \
    --patch_heads $patch_heads \
    --patch_layers $patch_layers \
    --patch_dropout $patch_dropout \
    --patch_ffn_expansion $patch_ffn_expansion \
    > logs/LongForecasting/$log_file_name
done
