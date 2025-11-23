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
model_name=TFDNet_autowavelet_xattn  # 主模型文件名保持不变，通过参数区分具体实现
data=ETTm1
seq_len=96

# --- 新增：小波模型专属超参数 ---
wavelet_type='db4' # 定义使用的小波类型 (例如: 'db4', 'coif1', 'sym3')
wavelet_lv='2 3 4' # 定义多尺度分析使用的分解层级 (注意：这里是字符串形式)

# --- 模型内部配置 ---
# 注意：我们将 mode 从 'IK' 改为 'add'，因为新的WaveletEncoder中实现的是加法融合
mode='add'
individual_factor=7 # 每个通道是否使用独立的线性层，7代表ETTh1的7个通道

# --- 循环进行不同预测长度的实验 ---
for pred_len in 96 192 336 720
do
    # --- 为本次实验定义独特的ID和日志文件名 ---
    # 格式: 数据集_模型变体_小波类型_输入长度_预测长度
    model_id_name=${data}_Wavelet_${wavelet_type}_${seq_len}_${pred_len}
    log_file_name=TFDNet_Wavelet_${data}_${wavelet_type}_${seq_len}_${pred_len}.log

	python -u run_longExp.py \
	--is_training 1 \
	--root_path $root_path \
	--data_path ETTm1.csv \
	--model_id $model_id_name \
	--model $model_name \
	--data $data \
	--features M \
	--seq_len $seq_len \
	--pred_len $pred_len \
	--enc_in 7 \
	--des 'Exp_Wavelet' \
	--individual_factor $individual_factor \
	--mode $mode \
	--batch_size 128 \
	--train_epochs 50 \
	--dropout 0.05 \
	--patience 10 \
	--learning_rate 0.00005 \
	--itr 1 \
  --wavelet_basis $wavelet_basis \
  --wavelet_levels $wavelet_lv > logs/LongForecasting/$log_file_name
done