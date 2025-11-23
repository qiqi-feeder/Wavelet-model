#!/bin/bash

# --- log dir ---
mkdir -p ./logs
mkdir -p ./logs/LongForecasting

root_path=./dataset/ETT-small
model_name=TFDNet_TwoBranch
data=ETTh1
seq_len=96

# AutoWavelet search space
wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

# STFT candidate
n_fft="16 32 64"

# model internal
mode="add"
individual_factor=7

for pred_len in 96 192 336 720
do
    model_id_name=${data}_AW_TwoBranch_${seq_len}_${pred_len}
    log_file_name=${model_name}_${data}_${seq_len}_${pred_len}.log

    python -u run_longExp.py \
        --is_training 1 \
        --root_path $root_path \
        --data_path ETTh1.csv \
        --model_id $model_id_name \
        --model $model_name \
        --data $data \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --enc_in 7 \
        --des 'AW_TwoBranch' \
        --individual_factor $individual_factor \
        --mode $mode \
        --batch_size 128 \
        --train_epochs 80 \
        --dropout 0.05 \
        --patience 10 \
        --learning_rate 0.00005 \
        --itr 3 \
        --wavelet_basis $wavelet_basis \
        --wavelet_levels $wavelet_levels \
        --use_stft_branch True \
        --n_fft $n_fft \
        --t_attn_dim 128 \
        --t_attn_heads 4 \
        --t_attn_dropout 0.1 \
        --t_attn_ffn_expansion 2 \
        > logs/LongForecasting/$log_file_name
done
