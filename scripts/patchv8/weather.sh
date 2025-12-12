#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

# ==================== 基础配置 ====================
root_path=./dataset/weather
data=custom
data_path=weather.csv
model_file=TFDNet_Patchv8
seq_len=96
enc_in=21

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

# 🔥 动态Router配置 (全部开启)
use_dynamic_router=1
router_hidden=128
router_kernel=7
router_multi_scale=1

# 训练参数
batch_size=128
train_epochs=40
patience=20
learning_rate=1e-3
dropout=0.05
itr=1

# ==================== pred_len=96 ====================
echo "========================================================"
echo ">>> Training Weather pred_len=96 (Dynamic Router Enabled)"
echo "========================================================"

pred_len=96
model_id=${data}_PatchV8_${seq_len}_${pred_len}
log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

echo "Config: Dynamic Router ON, seq_len=${seq_len}, pred_len=${pred_len}"
echo "Params: lr=${learning_rate}, dropout=${dropout}, batch=${batch_size}"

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
  --des "PatchV8_DynamicRouter" \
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

echo "✅ pred_len=96 completed!"
echo ""

# ==================== pred_len=192 ====================
echo "========================================================"
echo ">>> Training Weather pred_len=192 (Dynamic Router Enabled)"
echo "========================================================"

pred_len=192
model_id=${data}_PatchV8_${seq_len}_${pred_len}
log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

echo "Config: Dynamic Router ON, seq_len=${seq_len}, pred_len=${pred_len}"
echo "Params: lr=${learning_rate}, dropout=${dropout}, batch=${batch_size}"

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
  --des "PatchV8_DynamicRouter" \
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

# ==================== pred_len=336 ====================
echo "========================================================"
echo ">>> Training Weather pred_len=336 (Dynamic Router Enabled)"
echo "========================================================"

pred_len=336
model_id=${data}_PatchV8_${seq_len}_${pred_len}
log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

echo "Config: Dynamic Router ON, seq_len=${seq_len}, pred_len=${pred_len}"
echo "Params: lr=${learning_rate}, dropout=${dropout}, batch=${batch_size}"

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
  --des "PatchV8_DynamicRouter" \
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

echo "✅ pred_len=336 completed!"
echo ""

# ==================== pred_len=720 ====================
echo "========================================================"
echo ">>> Training Weather pred_len=720 (Dynamic Router Enabled)"
echo "========================================================"

pred_len=720
model_id=${data}_PatchV8_${seq_len}_${pred_len}
log_name=${data}_${model_file}_${seq_len}_${pred_len}.log

echo "Config: Dynamic Router ON, seq_len=${seq_len}, pred_len=${pred_len}"
echo "Params: lr=${learning_rate}, dropout=${dropout}, batch=${batch_size}"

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
  --des "PatchV8_DynamicRouter" \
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

echo "✅ pred_len=720 completed!"
echo ""
echo "========================================================"
echo "🎉 All Weather training tasks completed!"
echo "========================================================"
echo ""
echo "📊 Dynamic Router Configuration:"
echo "  - use_dynamic_router: 1 (ENABLED)"
echo "  - router_hidden: 128"
echo "  - router_kernel: 7"
echo "  - router_multi_scale: 1 (multi-scale feature extraction)"
echo ""
echo "📁 Check logs at: logs/LongForecasting/custom_TFDNet_Patchv8_96_*.log"