#!/bin/bash
set -e

mkdir -p ./logs/LongForecasting

root_path=./dataset/ETT-small
data=ETTh1
seq_len=96
model_file=TFDNet_Patchv4_ablation

wavelet_basis="db4 coif5 sym6"
wavelet_levels="1 2 3 4"

patch_len=16
patch_stride=8
patch_d_model=128
patch_heads=4
patch_layers=2
patch_dropout=0.1
patch_ffn_expansion=2

# ==== switches ====
use_trend_wavelet=True
use_trend_time_mlp=True
use_season_xattn=False
use_season_gate=True
use_season_time_mlp=True
season_head_type="patch"
trend_head_type="tcn"
# ===================

enc_in=7
batch_size=32
train_epochs=40
patience=10
learning_rate=5e-4
dropout=0.05
itr=1


for pred_len in 96 192 336 720
#for pred_len in 336
do
  model_id=${data}_PatchV4_${seq_len}_${pred_len}

  # ====== NEW: switches encoded into log name =======
  log_name=${data}_${model_file}_${seq_len}_${pred_len}\
_Sxattn$( [ $use_season_xattn = True ] && echo 1 || echo 0 )\
_Sgate$( [ $use_season_gate = True ] && echo 1 || echo 0 )\
_Stmlp$( [ $use_season_time_mlp = True ] && echo 1 || echo 0 )\
_TW$( [ $use_trend_wavelet = True ] && echo 1 || echo 0 )\
_TMLP$( [ $use_trend_time_mlp = True ] && echo 1 || echo 0 )\
_Head${trend_head_type}.log
  # ====== END log name build =======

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
    --trend_type $trend_head_type \
    --trend_tcn_channels 32 \
    --trend_tcn_layers 4 \
    --trend_tcn_kernel 3 \
    --trend_tcn_dropout 0.2 \
    --use_trend_wavelet $use_trend_wavelet \
    --use_trend_time_mlp $use_trend_time_mlp \
    --use_season_xattn $use_season_xattn \
    --use_season_gate $use_season_gate \
    --use_season_time_mlp $use_season_time_mlp \
    --season_head_type $season_head_type \
    > logs/LongForecasting/$log_name

done
