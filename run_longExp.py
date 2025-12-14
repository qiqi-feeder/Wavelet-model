import argparse
import os
import torch
from exp.exp_main import Exp_Main
import random
import numpy as np

fix_seed = 2021
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

parser = argparse.ArgumentParser(description='Autoformer & Transformer family for Time Series Forecasting')

# basic config
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model', type=str, required=True, default='TFDNet',
                    help='model name, options: [Autoformer, Informer, Transformer,TFDNet]')

# data loader
parser.add_argument('--data', type=str, required=False, default='ETTm2', help='dataset type')
parser.add_argument('--root_path', type=str, default='./Datasets', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTm2.csv', help='data file')
parser.add_argument('--features', type=str, default='M',
                    help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--freq', type=str, default='h',
                    help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

# forecasting task
parser.add_argument('--seq_len', type=int, default=720, help='input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help ='prediction sequence length')


# DLinear
parser.add_argument('--individual', action='store_true', default=False, help='DLinear: a linear layer for each variate(channel) individually')
#TFDNet
parser.add_argument('--individual_factor', type=int, default=7, help='individual_factor I for IK mode')
parser.add_argument('--kernel_num', type=int, default=4, help='Kernel number for MK mode')
parser.add_argument('--mode', type=str, default='MK', help='mode in seasonal blcok [gate,low_rank]')
parser.add_argument('--n_fft',nargs='+',type=int,default = [8,16,32], help='FFT length')
# Wavlet
# parser.add_argument('--wavelet', type=str, default='db4',
#                     help='wavelet type name used in pytorch_wavelets (e.g., db4, coif1, sym3)')
parser.add_argument('--wavelet_levels',nargs='+',type=int,default = [2, 3, 4], help='wavelet levels')
parser.add_argument('--wavelet_basis', nargs='+', default=["db4", "coif5", "sym6"])
# # 可选：是否启用 STFT 辅助分支（建议先开）
# parser.add_argument('--use_stft_branch', type=bool, default=True)
# # parser.add_argument('--n_fft', nargs='+', type=int, default=[16, 32, 64])
#
# Cross-Level Attention（可选，默认即可）
parser.add_argument('--attn_heads', type=int, default=4)
parser.add_argument('--attn_dropout', type=float, default=0.1)
parser.add_argument('--attn_ffn_expansion', type=int, default=2)
#
# # Trend 分支（可选）
# parser.add_argument('--trend_individual', type=bool, default=False)
#
# # Temporal Head（两分支通用，可选）
# parser.add_argument('--t_attn_dim', type=int, default=128)
# parser.add_argument('--t_attn_heads', type=int, default=4)
# parser.add_argument('--t_attn_dropout', type=float, default=0.1)
# parser.add_argument('--t_attn_ffn_expansion', type=int, default=2)

# patch
parser.add_argument('--patch_len', type=int, default=16)
parser.add_argument('--patch_stride', type=int, default=8)
parser.add_argument('--patch_d_model', type=int, default=128)
parser.add_argument('--patch_heads', type=int, default=4)
parser.add_argument('--patch_layers', type=int, default=2)
parser.add_argument('--patch_dropout', type=float, default=0.1)
parser.add_argument('--patch_ffn_expansion', type=int, default=2)
parser.add_argument('--patch_use_pos', type=int, default=1, help='use positional encoding for patch-level transformer')
parser.add_argument('--patch_token_mode', type=str, default='keep', help='how to handle patch tokens (keep / mean / cls)')
# 🆕 v9: Patch-sLSTM parameters (季节分支)
parser.add_argument('--patch_size', type=int, default=16, help='v9: patch size for sLSTM seasonal head')
parser.add_argument('--slstm_num_blocks', type=int, default=2, help='v9: number of sLSTM blocks')
parser.add_argument('--slstm_num_heads', type=int, default=4, help='v9: number of heads in sLSTM')
parser.add_argument('--slstm_conv1d_kernel', type=int, default=4, help='v9: conv1d kernel size in sLSTM')

# Channel Attention (v6)
parser.add_argument('--channel_d_model', type=int, default=64, help='hidden dimension for Channel Attention')
parser.add_argument('--channel_heads', type=int, default=4, help='number of heads for Channel Attention')
parser.add_argument('--channel_dropout', type=float, default=0.1, help='dropout rate for Channel Attention')

# Hierarchical Forecasting (v7)
parser.add_argument('--use_hierarchical_season', type=int, default=1, help='use hierarchical head for seasonal branch (1=True, 0=False)')
parser.add_argument('--hierarchical_coarse_ratio', type=int, default=4, help='coarse-to-fine ratio for hierarchical forecasting')
parser.add_argument('--hierarchical_channels', type=int, default=32, help='hidden channels in hierarchical head refinement network')
parser.add_argument('--freq_loss_weight', type=float, default=0.1, help='weight for frequency domain regularization loss')

# Dynamic Router (v8)
parser.add_argument('--router_hidden', type=int, default=128, help='hidden dimension for Dynamic Router')
parser.add_argument('--router_kernel', type=int, default=7, help='kernel size for local pattern extraction in Dynamic Router')
parser.add_argument('--router_multi_scale', type=int, default=1, help='use multi-scale feature extraction in Dynamic Router (1=True, 0=False)')

# Multi-scale PatchHead
parser.add_argument('--multi_patch_lens', type=str, default='',
                    help='多尺度 patch 长度列表，如 "16 32 64"；为空则退化为单头')
parser.add_argument('--multi_patch_strides', type=str, default='',
                    help='多尺度 patch stride 列表，如 "8 16 32"，长度需与 multi_patch_lens 相同')
parser.add_argument('--multi_patch_gate_type', type=str, default='mlp',
                    help='multi-scale head 的 gating 方式：scalar 或 mlp')


parser.add_argument('--use_s4_season', type=bool, default=False)
parser.add_argument('--use_s4_trend', type=bool, default=False)



# S4 组合方式: replace / parallel / serial_s4_first / serial_mlp_first
parser.add_argument('--s4_combine_mode', type=str, default='parallel')

# S4 内部参数
parser.add_argument('--s4_d_state', type=int, default=64)
parser.add_argument('--s4_rank', type=int, default=1)
parser.add_argument('--s4_init', type=str, default='hippo')
parser.add_argument('--s4_dropout', type=float, default=0.1)


# ============ Trend Head 相关新参数 ============
parser.add_argument('--trend_type', type=str, default='tcn',
                    help='type of trend head: "tcn" or "linear"')
parser.add_argument('--trend_hidden', type=int, default=0)
parser.add_argument('--trend_tcn_channels', type=int, default=32,
                    help='channels in Trend TCN head')
parser.add_argument('--trend_hybrid_gate_type', type=str, default='scalar')
parser.add_argument('--trend_tcn_layers', type=int, default=4,
                    help='number of TemporalBlock layers in Trend TCN head')
parser.add_argument('--trend_tcn_kernel', type=int, default=3,
                    help='kernel size of TemporalBlock in Trend TCN head')
parser.add_argument('--trend_tcn_dropout', type=float, default=0.2,
                    help='dropout in Trend TCN head')

# ============ v8 Dynamic Router 开关 ============
parser.add_argument('--use_dynamic_router', type=int, default=1,
                    help='v8: 1=use dynamic router, 0=use static gate (v4 style)')

parser.add_argument('--use_cycle', type=bool, default=False)
parser.add_argument('--cycle_len', type=int, default=24)

#CDM
parser.add_argument(
    '--use_trend_cdm',
    type=int,
    default=0,
    help='Whether to use channel mixing (CDM) in trend branch'
)


# ============ DishTS 参数 ============
parser.add_argument('--dishts_strategy', type=str, default='residual',
                    choices=['residual', 'direct'],
                    help='DishTS strategy: residual or direct')

# main_informer.py / main_autoformer.py 里 parser 部分

parser.add_argument('--use_ft_block', action='store_true',
                    help='Enable Feature-Temporal mixing block after TimeMLP')

parser.add_argument('--no_use_ft_block', dest='use_ft_block', action='store_false',
                    help='Disable Feature-Temporal mixing block')
parser.set_defaults(use_ft_block=True)   # 默认开启

parser.add_argument('--ft_feature_expansion', type=float, default=2.0,
                    help='Expansion ratio for feature-wise MLP in FeatureTemporalBlock')

parser.add_argument('--ft_time_expansion', type=float, default=2.0,
                    help='Expansion ratio for time-wise MLP in FeatureTemporalBlock')



# Formers
parser.add_argument('--store_attn', default=False, help='whether to predict unseen future data')
parser.add_argument('--kernel_size', type=int, default=25, help='decomposition-kernel')
parser.add_argument('--embed_type', type=int, default=0, help='0: default 1: value embedding + temporal embedding + positional embedding 2: value embedding + temporal embedding 3: value embedding + positional embedding 4: value embedding')
parser.add_argument('--enc_in', type=int, default=7,help='encoder input size') # DLinear with --individual, use this hyperparameter as the number of channels
parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
parser.add_argument('--c_out', type=int, default=7, help='output size')
parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
parser.add_argument('--d_ff', type=int, default=64, help='dimension of fcn')
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--factor', type=int, default=1, help='attn factor')
parser.add_argument('--distil', action='store_false',
                    help='whether to use distilling in encoder, using this argument means not using distilling',
                    default=True)
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
parser.add_argument('--embed', type=str, default='timeF',
                    help='time features encoding, options:[timeF, fixed, learned]')
# parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')




#ablation
parser.add_argument('--use_trend_wavelet', type=str, default='False')
parser.add_argument('--use_trend_time_mlp', type=str, default='False')
parser.add_argument('--use_season_xattn', type=str, default='True')
parser.add_argument('--use_season_gate', type=str, default='True')
parser.add_argument('--use_season_time_mlp', type=str, default='True')
parser.add_argument('--season_head_type', type=str, default='patch')
parser.add_argument('--trend_head_type', type=str, default='tcn')


# optimization
parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
parser.add_argument('--itr', type=int, default=3, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=1, help='train epochs')
parser.add_argument('--batch_size', type=int, default=128, help='batch size of train input data')
parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='Mixtureloss', help='loss function')
parser.add_argument('--lradj', type=str, default='TST', help='adjust learning rate')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
# GPU
parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
parser.add_argument('--gpu', type=int, default='0', help='gpu')
parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
parser.add_argument('--devices', type=str, default='0,1', help='device ids of multile gpus')
parser.add_argument('--test_flop', action='store_true', default=False, help='See utils/tools for usage')

args = parser.parse_args()
def str2bool(v):
    return v.lower() in ('true', '1', 'yes')

args.use_trend_wavelet = str2bool(args.use_trend_wavelet)
args.use_trend_time_mlp = str2bool(args.use_trend_time_mlp)
args.use_season_xattn = str2bool(args.use_season_xattn)
args.use_season_gate = str2bool(args.use_season_gate)
args.use_season_time_mlp = str2bool(args.use_season_time_mlp)


args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

if args.use_gpu and args.use_multi_gpu:
    args.dvices = args.devices.replace(' ', '')
    device_ids = args.devices.split(',')
    args.device_ids = [int(id_) for id_ in device_ids]
    args.gpu = args.device_ids[0]

print('Args in experiment:')
print(args)

Exp = Exp_Main

if args.is_training:
    for ii in range(args.itr):
        # setting record of experiments
        setting = '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
        exp.train(setting)

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting)

        if args.do_predict:
            print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.predict(setting, True)

        torch.cuda.empty_cache()
else:
    ii = 0
    setting = '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(args.model_id,
                                                                                                  args.model,
                                                                                                  args.data,
                                                                                                  args.features,
                                                                                                  args.seq_len,
                                                                                                  args.label_len,
                                                                                                  args.pred_len,
                                                                                                  args.d_model,
                                                                                                  args.n_heads,
                                                                                                  args.e_layers,
                                                                                                  args.d_layers,
                                                                                                  args.d_ff,
                                                                                                  args.factor,
                                                                                                  args.embed,
                                                                                                  args.distil,
                                                                                                  args.des, ii)

    exp = Exp(args)  # set experiments
    print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
    exp.test(setting, test=1)
    torch.cuda.empty_cache()
