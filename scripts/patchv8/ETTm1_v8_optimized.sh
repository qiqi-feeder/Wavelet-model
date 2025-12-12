#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

# ==================== 优化配置 ====================
root_path=./dataset/ETT-small
data=ETTm1
data_path=ETTm1.csv
model_file=TFDNet_Patchv8
seq_len=96
enc_in=7

# 🔥 核心优化参数
use_dynamic_router=0  # 先测试静态gate,基于分析ETTm1高频数据更适合全局统计
wavelet_basis="db4 coif5"  # 减少专家数量从3个到2个
wavelet_levels="1 2 3"     # 减少level从4个到3个,总专家数从12降到6

# Patch配置(简化模型)
patch_len=16
patch_stride=8
patch_d_model=96        # 从128降低到96,减少25%
patch_heads=4
patch_layers=1          # 从2层减少到1层
patch_dropout=0.2       # 从0.1增强到0.2
patch_ffn_expansion=2

# TCN配置(简化模型)
trend_type=tcn
trend_tcn_channels=24   # 从32降低到24,减少25%
trend_tcn_layers=3      # 从4层减少到3层
trend_tcn_kernel=3
trend_tcn_dropout=0.25  # 从0.2增强到0.25

# Router配置(如果使用动态router)
router_hidden=96        # 从128降低到96
router_kernel=5         # 从7降低到5,减小感受野
router_multi_scale=0    # 禁用多尺度,简化模型

itr=1

# ==================== pred_len=96 配置 ====================
echo "========================================================"
echo ">>> Training pred_len=96 (Optimized: Static Gate + Strong Regularization)"
echo "========================================================"

pred_len=96

# 优化后的训练参数
batch_size_96=64
train_epochs_96=40
patience_96=5           # 从10降低到5,更激进的早停
learning_rate_96=5e-4   # 从1e-3降低到5e-4,降低50%
dropout_96=0.15         # 从0.05增强到0.15,提升3倍

model_id=${data}_PatchV8_Opt_${seq_len}_${pred_len}
log_name=${data}_${model_file}_opt_${seq_len}_${pred_len}.log

echo "Optimizations:"
echo "  - Router: Static Gate (use_dynamic_router=0)"
echo "  - Experts: 6 (2 basis × 3 levels, reduced from 12)"
echo "  - Model: Simplified (patch_d_model=96, layers=1)"
echo "  - Regularization: Strong (dropout=0.15, lr=5e-4)"
echo "  - Early Stop: Aggressive (patience=5)"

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
  --des "PatchV8_Optimized_Static" \
  --mode add \
  --kernel_size 25 \
  --batch_size $batch_size_96 \
  --train_epochs $train_epochs_96 \
  --patience $patience_96 \
  --learning_rate $learning_rate_96 \
  --dropout $dropout_96 \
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

echo "✅ pred_len=96 optimized training completed!"
echo ""

# ==================== pred_len=192 配置 ====================
echo "========================================================"
echo ">>> Training pred_len=192 (Optimized)"
echo "========================================================"

pred_len=192

batch_size_192=64
train_epochs_192=40
patience_192=6          # 从10降低到6
learning_rate_192=3e-4  # 从1e-3降低到3e-4,降低70%
dropout_192=0.2         # 从0.05增强到0.2,提升4倍

model_id=${data}_PatchV8_Opt_${seq_len}_${pred_len}
log_name=${data}_${model_file}_opt_${seq_len}_${pred_len}.log

echo "Params: lr=${learning_rate_192}, dropout=${dropout_192}, patience=${patience_192}"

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
  --des "PatchV8_Optimized_Static" \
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

echo "✅ pred_len=192 optimized training completed!"
echo ""

# ==================== pred_len=336 配置 ====================
echo "========================================================"
echo ">>> Training pred_len=336 (Optimized)"
echo "========================================================"

pred_len=336

batch_size_336=64
train_epochs_336=40
patience_336=7          # 从10降低到7
learning_rate_336=2e-4  # 从1e-3降低到2e-4,降低80%
dropout_336=0.25        # 从0.05增强到0.25,提升5倍

model_id=${data}_PatchV8_Opt_${seq_len}_${pred_len}
log_name=${data}_${model_file}_opt_${seq_len}_${pred_len}.log

echo "Params: lr=${learning_rate_336}, dropout=${dropout_336}, patience=${patience_336}"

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
  --des "PatchV8_Optimized_Static" \
  --mode add \
  --kernel_size 25 \
  --batch_size $batch_size_336 \
  --train_epochs $train_epochs_336 \
  --patience $patience_336 \
  --learning_rate $learning_rate_336 \
  --dropout $dropout_336 \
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

echo "✅ pred_len=336 optimized training completed!"
echo ""

# ==================== pred_len=720 配置 ====================
echo "========================================================"
echo ">>> Training pred_len=720 (Optimized)"
echo "========================================================"

pred_len=720

batch_size_720=64
train_epochs_720=40
patience_720=8          # 从10降低到8
learning_rate_720=1e-4  # 从1e-3降低到1e-4,降低90%
dropout_720=0.3         # 从0.05增强到0.3,提升6倍

model_id=${data}_PatchV8_Opt_${seq_len}_${pred_len}
log_name=${data}_${model_file}_opt_${seq_len}_${pred_len}.log

echo "Params: lr=${learning_rate_720}, dropout=${dropout_720}, patience=${patience_720}"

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
  --des "PatchV8_Optimized_Static" \
  --mode add \
  --kernel_size 25 \
  --batch_size $batch_size_720 \
  --train_epochs $train_epochs_720 \
  --patience $patience_720 \
  --learning_rate $learning_rate_720 \
  --dropout $dropout_720 \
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

echo "✅ pred_len=720 optimized training completed!"
echo ""
echo "========================================================"
echo "🎉 All optimized training tasks completed!"
echo "========================================================"
echo ""
echo "📊 Summary of Optimizations:"
echo "  1. Router: Static Gate (better for high-frequency ETTm1)"
echo "  2. Experts: Reduced from 12 to 6 (2×3)"
echo "  3. Model: Simplified architecture (-25% capacity)"
echo "  4. Regularization: 3-6x stronger dropout"
echo "  5. Learning Rate: 50-90% lower"
echo "  6. Early Stop: More aggressive (patience 5-8)"
echo ""
echo "📁 Check logs at: logs/LongForecasting/ETTm1_TFDNet_Patchv8_opt_*.log"