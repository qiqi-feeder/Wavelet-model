#!/bin/bash

# --- 检查并创建日志目录 ---
if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi

# --- 基础模型和数据集配置 ---
root_path=./dataset/ETT-small
model_name=TFDNet_autowavelet_xattn   # 注意这里换成新模型文件
data=ETTh1
seq_len=96

# --- 新增：自动小波结构搜索专属超参 ---
wavelet_basis="db4 coif5 sym6"   # 多小波基候选
wavelet_lv="1 2 3 4"             # 多层级候选（自动选择用）

# --- 模型内部配置 ---
mode='add'
individual_factor=7

# --- 预测长度实验 ---
for pred_len in 96 192 336 720
do
    model_id_name=${data}_AutoWavelet_${seq_len}_${pred_len}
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
    --des 'AutoWavelet_Search' \
    --individual_factor $individual_factor \
    --mode $mode \
    --batch_size 128 \
    --train_epochs 50 \
    --dropout 0.05 \
    --patience 20 \
    --learning_rate 0.00005 \
    --itr 1 \
    --wavelet_basis $wavelet_basis \
    --wavelet_levels $wavelet_lv > logs/LongForecasting/$log_file_name
done
