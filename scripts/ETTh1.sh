#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

root_path=./dataset/ETT-small
data=ETTh1
seq_len=96
model_file=TFDNet_Patchv8  # <--- 修改为 V8 模型文件

wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

# --- 关键参数调整 (以匹配你之前 V4 dm512 的高分结果) ---
patch_len=16
patch_stride=8
patch_d_model=512    # <--- 恢复到 512，确保模型容量足够，复现短周期高分
patch_heads=8        # <--- 配合 dm512，将头数改为 8
patch_layers=2       # 保持 V4 的 2 层
patch_dropout=0.1    # 保持 0.1
patch_ffn_expansion=2

enc_in=7
batch_size=64
train_epochs=40
patience=10
learning_rate=1e-3
dropout=0.1          # <--- 建议设为 0.1 (原0.05)，配合 V8 稳定长周期预测
itr=1

for pred_len in 96 192 336 720
do
  model_id=${data}_PatchV8_${seq_len}_${pred_len}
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
    --des "PatchV8_StabilizedTCN_dm512" \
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
    > logs/LongForecasting/$log_name
done