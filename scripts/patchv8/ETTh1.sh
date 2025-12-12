#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

# -------------------- 路径配置 --------------------
root_path=./dataset/ETT-small
data_path=ETTh1.csv
data=ETTh1
enc_in=7

# -------------------- 模型配置 --------------------
seq_len=96
model_file=TFDNet_Patchv8

wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

# 🆕 Dynamic Router 参数 (v8核心创新)
router_hidden=128
router_kernel=7
router_multi_scale=1  # 启用多尺度特征提取

# -------------------- 训练参数 --------------------
batch_size=64
train_epochs=40
patience=10
learning_rate=1e-3
dropout=0.05
itr=1

for pred_len in 96 192
do
  model_id=ETTh1_PatchV8_${seq_len}_${pred_len}
  log_name=ETTh1_${model_file}_${seq_len}_${pred_len}.log

  # 🔥 根据pred_len决定是否使用动态router
  if [ $pred_len -le 192 ]; then
    use_dynamic_router=0  # 短期预测：使用静态gate (v4风格)
    routing_desc="StaticGate"
  else
    use_dynamic_router=1  # 长期预测：使用动态router (v8风格)
    routing_desc="DynamicRouter"
  fi

  echo "Training ${model_id} with ${routing_desc} (use_dynamic_router=${use_dynamic_router})..."

  python -u run_longExp.py \
    --is_training 1 \
    --root_path $root_path \
    --data_path $data_path \
    --model_id $model_id \
    --model $model_file \
    --data $data \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in $enc_in \
    --des "PatchV8_${routing_desc}" \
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
    --router_hidden $router_hidden \
    --router_kernel $router_kernel \
    --router_multi_scale $router_multi_scale \
    --use_dynamic_router $use_dynamic_router \
    --trend_type tcn \
    --trend_tcn_channels 32 \
    --trend_tcn_layers 4 \
    --trend_tcn_kernel 3 \
    --trend_tcn_dropout 0.2 \
    > logs/LongForecasting/$log_name
done