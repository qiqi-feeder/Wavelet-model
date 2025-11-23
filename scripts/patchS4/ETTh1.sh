#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

root_path=./dataset/ETT-small
data=ETTh1
seq_len=96
model_file=TFDNet_S4

wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

patch_len=16
patch_stride=8
patch_d_model=128
patch_heads=4
patch_layers=2
patch_dropout=0.1
patch_ffn_expansion=2



enc_in=7
batch_size=64
train_epochs=40
patience=10
learning_rate=1e-3
dropout=0.05
itr=1

for pred_len in 96 192 336 720
do
  model_id=${data}_PatchV4_${seq_len}_${pred_len}_p${patch_len}s${patch_stride}_dm${patch_d_model}_h${patch_heads}_l${patch_layers}_s4S${use_s4_season}_s4T${use_s4_trend}_ds${s4_d_state}_r${s4_rank}
  log_name=${model_id}.log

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
    --des "PatchV4_MLPTrend" \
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
    --use_s4_season True \
    --use_s4_trend True \
    --s4_combine_mode serial_s4_first \
    --s4_d_state 96 \
    --s4_rank 1 \
    --s4_init legs \
    --s4_dropout 0.1\
    > logs/LongForecasting/$log_name
done
