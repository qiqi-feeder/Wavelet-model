#!/bin/bash

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi
if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi

model_name=TFDNet_Patchv3
root_path=./dataset/ETT-small
seq_len=96
mode=add
individual_factor=7

wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

patch_len=16
patch_stride=8
patch_d_model=128
patch_heads=4
patch_layers=2
patch_dropout=0.1
patch_ffn_expansion=2

for pred_len in 96 192 336 720
do
    python -u run_longExp.py \
    --is_training 1 \
    --data_path ETTm1.csv \
    --model_id ETTm1_${seq_len}_${pred_len}_AW_PatchHead \
    --model $model_name \
    --data ETTm1 \
    --root_path $root_path \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --des 'AW_PatchHead' \
    --enc_in 7 \
    --individual_factor $individual_factor \
    --mode $mode \
    --batch_size 128 \
    --train_epochs 80 \
    --patience 20 \
    --learning_rate 0.00005 \
    --itr 3 \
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
    >logs/LongForecasting/${model_name}_ETTm1_${seq_len}_${pred_len}.log
done
