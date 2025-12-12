#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

# ==================== 基础配置 ====================
root_path=./dataset/ETT-small
data=ETTh1
data_path=ETTh1.csv
model_file=TFDNet_Patchv8
seq_len=96
enc_in=7

# --- 模型通用参数 (所有pred_len共享) ---
wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

patch_len=16
patch_stride=8
patch_d_model=128
patch_heads=4
patch_layers=2
patch_dropout=0.1
patch_ffn_expansion=2

trend_type=tcn
trend_tcn_channels=32
trend_tcn_layers=4
trend_tcn_kernel=3
trend_tcn_dropout=0.2

router_hidden=128
router_kernel=7
router_multi_scale=1

itr=1

# ==================== pred_len=96 配置 ====================
echo "========================================================"
echo ">>> Training pred_len=96 (Static Gate)"
echo "========================================================"

pred_len=96
use_dynamic_router=0  # 使用静态gate

# 96步专用训练参数
batch_size_96=64
train_epochs_96=40
patience_96=10
learning_rate_96=0.0005
dropout_96=0.1

model_id=${data}_PatchV8_${seq_len}_${pred_len}
log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

# echo "Params: lr=${learning_rate_96}, dropout=${dropout_96}, batch=${batch_size_96}, router=${use_dynamic_router}"

# python -u run_longExp.py \
#   --is_training 1 \
#   --root_path $root_path \
#   --data_path $data_path \
#   --model_id $model_id \
#   --model $model_file \
#   --data $data \
#   --features M \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --enc_in $enc_in \
#   --des "PatchV8_StaticGate" \
#   --mode add \
#   --kernel_size 25 \
#   --batch_size $batch_size_96 \
#   --train_epochs $train_epochs_96 \
#   --patience $patience_96 \
#   --learning_rate $learning_rate_96 \
#   --dropout $dropout_96 \
#   --itr $itr \
#   --wavelet_basis $wavelet_basis \
#   --wavelet_levels $wavelet_levels \
#   --patch_len $patch_len \
#   --patch_stride $patch_stride \
#   --patch_d_model $patch_d_model \
#   --patch_heads $patch_heads \
#   --patch_layers $patch_layers \
#   --patch_dropout $patch_dropout \
#   --patch_ffn_expansion $patch_ffn_expansion \
#   --trend_type $trend_type \
#   --trend_tcn_channels $trend_tcn_channels \
#   --trend_tcn_layers $trend_tcn_layers \
#   --trend_tcn_kernel $trend_tcn_kernel \
#   --trend_tcn_dropout $trend_tcn_dropout \
#   --router_hidden $router_hidden \
#   --router_kernel $router_kernel \
#   --router_multi_scale $router_multi_scale \
#   --use_dynamic_router $use_dynamic_router \
#   > logs/LongForecasting/$log_name

# echo "✅ pred_len=96 completed!"
# echo ""

# ==================== pred_len=192 配置 ====================
echo "========================================================"
echo ">>> Training pred_len=192 (Static Gate)"
echo "========================================================"

pred_len=192
use_dynamic_router=0  # 使用静态gate

# 192步专用训练参数
batch_size_192=256
train_epochs_192=40
patience_192=10
learning_rate_192=0.001
dropout_192=0.05

model_id=${data}_PatchV8_${seq_len}_${pred_len}
log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

echo "Params: lr=${learning_rate_192}, dropout=${dropout_192}, batch=${batch_size_192}, router=${use_dynamic_router}"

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
  --des "PatchV8_StaticGate" \
  --mode add \
  --kernel_size 25 \
  --batch_size $batch_size_192 \
  --train_epochs $train_epochs_192 \
  --patience $patience_192 \
  --learning_rate $learning_rate_192 \
  --dropout $dropout_192 \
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
  --router_hidden $router_hidden \
  --router_kernel $router_kernel \
  --router_multi_scale $router_multi_scale \
  --use_dynamic_router $use_dynamic_router \
  > logs/LongForecasting/$log_name

echo "✅ pred_len=192 completed!"
echo ""

# # ==================== pred_len=336 配置 ====================
# echo "========================================================"
# echo ">>> Training pred_len=336 (Dynamic Router)"
# echo "========================================================"

# pred_len=336
# use_dynamic_router=1  # 使用动态router

# # 336步专用训练参数
# batch_size_336=64
# train_epochs_336=40
# patience_336=10
# learning_rate_336=0.0005
# dropout_336=0.1

# model_id=${data}_PatchV8_${seq_len}_${pred_len}
# log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

# echo "Params: lr=${learning_rate_336}, dropout=${dropout_336}, batch=${batch_size_336}, router=${use_dynamic_router}"

# python -u run_longExp.py \
#   --is_training 1 \
#   --root_path $root_path \
#   --data_path $data_path \
#   --model_id $model_id \
#   --model $model_file \
#   --data $data \
#   --features M \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --enc_in $enc_in \
#   --des "PatchV8_DynamicRouter" \
#   --mode add \
#   --kernel_size 25 \
#   --batch_size $batch_size_336 \
#   --train_epochs $train_epochs_336 \
#   --patience $patience_336 \
#   --learning_rate $learning_rate_336 \
#   --dropout $dropout_336 \
#   --itr $itr \
#   --wavelet_basis $wavelet_basis \
#   --wavelet_levels $wavelet_levels \
#   --patch_len $patch_len \
#   --patch_stride $patch_stride \
#   --patch_d_model $patch_d_model \
#   --patch_heads $patch_heads \
#   --patch_layers $patch_layers \
#   --patch_dropout $patch_dropout \
#   --patch_ffn_expansion $patch_ffn_expansion \
#   --trend_type $trend_type \
#   --trend_tcn_channels $trend_tcn_channels \
#   --trend_tcn_layers $trend_tcn_layers \
#   --trend_tcn_kernel $trend_tcn_kernel \
#   --trend_tcn_dropout $trend_tcn_dropout \
#   --router_hidden $router_hidden \
#   --router_kernel $router_kernel \
#   --router_multi_scale $router_multi_scale \
#   --use_dynamic_router $use_dynamic_router \
#   > logs/LongForecasting/$log_name

# echo "✅ pred_len=336 completed!"
# echo ""

# # ==================== pred_len=720 配置 ====================
# echo "========================================================"
# echo ">>> Training pred_len=720 (Dynamic Router)"
# echo "========================================================"

# pred_len=720
# use_dynamic_router=1  # 使用动态router

# # 720步专用训练参数
# batch_size_720=64
# train_epochs_720=40
# patience_720=10
# learning_rate_720=0.0005
# dropout_720=0.1

# model_id=${data}_PatchV8_${seq_len}_${pred_len}
# log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

# echo "Params: lr=${learning_rate_720}, dropout=${dropout_720}, batch=${batch_size_720}, router=${use_dynamic_router}"

# python -u run_longExp.py \
#   --is_training 1 \
#   --root_path $root_path \
#   --data_path $data_path \
#   --model_id $model_id \
#   --model $model_file \
#   --data $data \
#   --features M \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --enc_in $enc_in \
#   --des "PatchV8_DynamicRouter" \
#   --mode add \
#   --kernel_size 25 \
#   --batch_size $batch_size_720 \
#   --train_epochs $train_epochs_720 \
#   --patience $patience_720 \
#   --learning_rate $learning_rate_720 \
#   --dropout $dropout_720 \
#   --itr $itr \
#   --wavelet_basis $wavelet_basis \
#   --wavelet_levels $wavelet_levels \
#   --patch_len $patch_len \
#   --patch_stride $patch_stride \
#   --patch_d_model $patch_d_model \
#   --patch_heads $patch_heads \
#   --patch_layers $patch_layers \
#   --patch_dropout $patch_dropout \
#   --patch_ffn_expansion $patch_ffn_expansion \
#   --trend_type $trend_type \
#   --trend_tcn_channels $trend_tcn_channels \
#   --trend_tcn_layers $trend_tcn_layers \
#   --trend_tcn_kernel $trend_tcn_kernel \
#   --trend_tcn_dropout $trend_tcn_dropout \
#   --router_hidden $router_hidden \
#   --router_kernel $router_kernel \
#   --router_multi_scale $router_multi_scale \
#   --use_dynamic_router $use_dynamic_router \
#   > logs/LongForecasting/$log_name

# echo "✅ pred_len=720 completed!"
# echo ""
echo "========================================================"
echo "🎉 All training tasks completed!"
echo "========================================================"