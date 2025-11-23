#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

# -------------------- 基础配置 --------------------
root_path=./dataset/ETT-small
data=ETTh1

# [重要修改] 增加回看窗口长度，解决长时预测信息不足的问题
# 建议值: 336 或 512 (ETTh1 周期性较强，336=14天数据，通常效果显著优于 96)
seq_len=96

# [重要修改] 指向新的模型文件 (请确保文件名匹配)
model_file=TFDNet_Patchv8

# -------------------- 小波参数 --------------------
wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

# -------------------- Patch & Head 参数 --------------------
patch_len=16
patch_stride=8
patch_d_model=128
patch_heads=4      # 代码中保留了参数定义，虽然 PatchHead 主要用 MLP
patch_layers=2
patch_dropout=0.1
patch_ffn_expansion=2

# -------------------- 趋势分支参数 --------------------
trend_type=tcn
trend_tcn_channels=32
trend_tcn_layers=4
trend_tcn_kernel=3
trend_tcn_dropout=0.2

# -------------------- 训练参数 --------------------
enc_in=7
batch_size=64    # 如果显存不足 (因为 seq_len 变大)，可调小至 32
train_epochs=40
patience=10
learning_rate=0.0005  # seq_len 变长后，适当降低 LR 有助于稳定收敛，原为 1e-3
dropout=0.1           # 增加了 Channel Interaction，适当增加 dropout 防止过拟合，原为 0.05
itr=1

# -------------------- 循环预测 --------------------
for pred_len in 96 192 336 720
do
  # 更新 Model ID 以体现 seq_len 和 CI (Channel Interaction)
  model_id=${data}_PatchV5_CI_${seq_len}_${pred_len}
  log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

  echo "Training ${model_id} ..."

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
    --des "PatchV5_CI_seq${seq_len}" \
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
    --trend_type $trend_type \
    --trend_tcn_channels $trend_tcn_channels \
    --trend_tcn_layers $trend_tcn_layers \
    --trend_tcn_kernel $trend_tcn_kernel \
    --trend_tcn_dropout $trend_tcn_dropout \
    > logs/LongForecasting/$log_name
done