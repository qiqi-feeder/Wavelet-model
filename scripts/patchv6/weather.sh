#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

root_path=./dataset/weather
data=custom
seq_len=96
model_file=TFDNet_Patchv6

wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

patch_len=16
patch_stride=8
patch_d_model=128
patch_heads=4
patch_layers=2
patch_dropout=0.1
patch_ffn_expansion=2

# 🆕 Channel Attention 参数 (v6新增)
# Weather数据集有21个变量，跨变量建模预期效果显著
channel_d_model=64
channel_heads=4
channel_dropout=0.1

enc_in=21
batch_size=128
train_epochs=80
patience=20
learning_rate=1e-3
dropout=0.05
itr=1

for pred_len in 96 192 336 720
do
  model_id=weather_PatchV6_${seq_len}_${pred_len}
  log_name=weather_${model_file}_${seq_len}_${pred_len}.log

  python -u run_longExp.py \
    --is_training 1 \
    --root_path $root_path \
    --data_path weather.csv \
    --model_id $model_id \
    --model $model_file \
    --data $data \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in $enc_in \
    --des "PatchV6_ChannelMixing" \
    --mode add \
    --kernel_size 25 \
    --batch_size $batch_size \
    --train_epochs $train_epochs \
    --patience $patience \
    --learning_rate $learning_rate \
    --lradj constant \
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
    --trend_type tcn \
    --trend_tcn_channels 32 \
    --trend_tcn_layers 4 \
    --trend_tcn_kernel 3 \
    --trend_tcn_dropout 0.2 \
    > logs/LongForecasting/$log_name
done