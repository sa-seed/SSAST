# -*- coding: utf-8 -*-
# @Time    : 6/11/21 12:57 AM
# @Author  : Yuan Gong
# @Affiliation  : Massachusetts Institute of Technology
# @Email   : yuangong@mit.edu
# @File    : run.py

import argparse
import os
import ast
import pickle
import sys
import time
import torch
from torch.utils.data import WeightedRandomSampler
basepath = os.path.dirname(os.path.dirname(sys.path[0]))
sys.path.append(basepath)
import dataloader
from models import ASTModel
from models import AMBAModel
import numpy as np
from traintest import train, validate
from traintest_mask import trainmask
from ssast.src.icbhi_dataset import ICBHIDataset
from ssast.src.augmentation import SpecAugment
from torchvision import transforms
# from models.fenghe import wConv2d
import torch.nn as nn
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# from ptflops import get_model_complexity_info
# import torch
# import torchvision.models as models 
# from models.ast_models import ASTModel
# import timm

# # model = VisionMamba()  # 示例模型，可替换为你的模型
# # input_size = (1,128,1024)  
# # flops, params = get_model_complexity_info(
# #     model, 
# #     input_size, 
# #     as_strings=True,   # 返回易读的字符串（如"1.23 GFLOPs"）
# #     print_per_layer_stat=True  # 打印每层的计算量
# # )

# # print(f"FLOPs: {flops}")
# # print(f"Params: {params}")
# model = ASTModel(label_dim=527,
#                  fshape=16, tshape=16, fstride=10, tstride=10,
#                  input_fdim=128, input_tdim=1024, model_size='base',
#                  pretrain_stage=False, load_pretrained_mdl_path='/home/respiration/Desktop/WJK/SSAST-Base-Patch-400.pth',
#                  use_tf_attention=True, tf_attention_layers=None ,depth=24 ).cuda()
# for param in model.parameters():
#     param.data = param.data.cuda()
# if hasattr(model, 'cls_token'):
#     model.cls_token.data = model.cls_token.data.cuda()
# with torch.cuda.device(0), torch.no_grad():   # 指定 GPU（如果有）
#         for module in model.modules():
#             if isinstance(module, timm.models.vision_transformer.Attention):
#                 if not hasattr(module, 'head_dim'):
#                     module.head_dim = module.qkv.in_features // module.num_heads

#         dummy_input = torch.randn(1, 3, 224, 224).to(next(model.parameters()).device)
#         flops, params = get_model_complexity_info(model, (1, 128, 1024), as_strings=True, print_per_layer_stat=True)
#         print(f"FLOPs: {flops}")
#         print(f"Params: {params}")


# sys.path.append('/share/naplab/users/ss6928/ssast/modules')
sys.path.append('/home/respiration/SYF/ssast/src/vim/models_mamba.py')
print("I am process %s, running on %s: starting (%s)" % (os.getpid(), os.uname()[1], time.asctime()))

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("--data-train", type=str, default='/home/respiration/Desktop/WJK/train_dataset.json', help="training data json")
parser.add_argument("--data-val", type=str, default='/home/respiration/Desktop/WJK/test_dataset.json', help="validation data json")
parser.add_argument("--data-eval", type=str, default='/home/respiration/Desktop/WJK/test_dataset.json', help="evaluation data json")
parser.add_argument("--label-csv", type=str, default='/home/respiration/Desktop/WJK/ast-master/egs/esc50/data/esc_class_labels_indices.csv', help="csv with class labels")
parser.add_argument("--n_class", type=int, default=4, help="number of classes")

parser.add_argument("--dataset", type=str,default='esc50', help="the dataset used for training")
parser.add_argument("--dataset_mean", type=float, default=-4.2677393,help="the dataset mean, used for input normalization")
parser.add_argument("--dataset_std", type=float, default=4.5689974,help="the dataset std, used for input normalization")
parser.add_argument("--target_length", type=int,default=1024, help="the input length in frames")
parser.add_argument("--num_mel_bins", type=int, default=128, help="number of input mel bins")
parser.add_argument("--num_workers", type=int, default=0, help="number of num_workers")
#icbhi augments
parser.add_argument('--data_folder', type=str, default='/home/respiration/SYF/m2d-master/m2d-master/app/icbhi_sprs/data/icbhi_dataset')
parser.add_argument('--class_split', type=str, default='lungsound',
                        help='lungsound: (normal, crackles, wheezes, both), diagnosis: (healthy, chronic diseases, non-chronic diseases)')
parser.add_argument('--n_cls', type=int, default=4,
                        help='set k-way classification problem')
parser.add_argument('--test_fold', type=str, default='official', choices=['official', '0', '1', '2', '3', '4'],
                        help='test fold to use official 60-40 split or 80-20 split from RespireNet')
parser.add_argument('--weighted_sampler', action='store_true',
                        help='weighted sampler inversly proportional to class ratio')
parser.add_argument('--stetho_id', type=int, default=-1, 
                        help='stethoscope device id, use only when finetuning on each stethoscope data')
parser.add_argument('--sample_rate', type=int,  default=16000, 
                        help='sampling rate when load audio data, and it denotes the number of samples per one second')
parser.add_argument('--butterworth_filter', type=int, default=None, 
                        help='apply specific order butterworth band-pass filter')
parser.add_argument('--desired_length', type=int,  default=8, 
                        help='fixed length size of individual cycle')
parser.add_argument('--nfft', type=int, default=1024,
                        help='the frequency size of fast fourier transform')
parser.add_argument('--n_mels', type=int, default=128,
                        help='the number of mel filter banks')
parser.add_argument('--concat_aug_scale', type=float,  default=0, 
                        help='to control the number (scale) of concatenation-based augmented samples')
parser.add_argument('--pad_types', type=str,  default='repeat', 
                        help='zero: zero-padding, repeat: padding with duplicated samples, aug: padding with augmented samples')
parser.add_argument('--resz', type=float, default=1, 
                        help='resize the scale of mel-spectrogram')
parser.add_argument('--raw_augment', type=int, default=0, 
                        help='control how many number of augmented raw audio samples')
parser.add_argument('--specaug_policy', type=str, default='icbhi_ast_sup', 
                        help='policy (argument values) for SpecAugment')
parser.add_argument('--specaug_mask', type=str, default='mean', 
                        help='specaug mask value', choices=['mean', 'zero'])




parser.add_argument("--exp-dir", type=str, default="/home/respiration/SYF/ssast/exp", help="directory to dump experiments")
parser.add_argument('--lr', '--learning-rate', default=0.00005, type=float, metavar='LR', help='initial learning rate')#1e-4
parser.add_argument('--warmup', help='if use warmup learning rate scheduler', type=ast.literal_eval, default='True')
parser.add_argument("--optim", type=str, default="adam", help="training optimizer", choices=["sgd", "adam"])
parser.add_argument('-b', '--batch-size', default=10, type=int, metavar='N', help='mini-batch size')#8
parser.add_argument('-w', '--num-workers', default=16, type=int, metavar='NW', help='# of workers for dataloading (default: 32)')
parser.add_argument("--n-epochs", type=int, default=15, help="number of maximum training epochs")
# only used in pretraining stage or from-scratch fine-tuning experiments
parser.add_argument("--lr_patience", type=int, default=1, help="how many epoch to wait to reduce lr if mAP doesn't improve")
parser.add_argument('--adaptschedule', help='if use adaptive scheduler ', type=ast.literal_eval, default='False')

parser.add_argument("--n-print-steps", type=int, default=100, help="number of steps to print statistics")
parser.add_argument('--save_model', default='False',help='save the models or not', type=ast.literal_eval)

parser.add_argument('--freqm', help='frequency mask max length', type=int, default=48)
parser.add_argument('--timem', help='time mask max length', type=int, default=192)
parser.add_argument("--mixup", type=float, default=0.5, help="how many (0-1) samples need to be mixup during training")
parser.add_argument("--bal", type=str, default=None, help="use balanced sampling or not")
# the stride used in patch spliting, e.g., for patch size 16*16, a stride of 16 means no overlapping, a stride of 10 means overlap of 6.
# during self-supervised pretraining stage, no patch split overlapping is used (to aviod shortcuts), i.e., fstride=fshape and tstride=tshape
# during fine-tuning, using patch split overlapping (i.e., smaller {f,t}stride than {f,t}shape) improves the performance.
# it is OK to use different {f,t} stride in pretraining and finetuning stages (though fstride is better to keep the same)
# but {f,t}stride in pretraining and finetuning stages must be consistent.
parser.add_argument("--fstride", type=int,default=10, help="soft split freq stride, overlap=patch_size-stride")
parser.add_argument("--tstride", type=int,default=10,help="soft split time stride, overlap=patch_size-stride")
parser.add_argument("--fshape", type=int,default=16, help="shape of patch on the frequency dimension")
parser.add_argument("--tshape", type=int,default=16, help="shape of patch on the time dimension")
parser.add_argument('--model_size', help='the size of AST models', type=str, default='base')#parser.add_argument('--model_size', help='the size of AST models', type=str, default='base384')

parser.add_argument("--task", type=str, default='ft_avgtok', help="pretraining or fine-tuning task", choices=["ft_avgtok", "ft_cls", "pretrain_mpc", "pretrain_mpg", "pretrain_joint"])

# pretraining augments
#parser.add_argument('--pretrain_stage', help='True for self-supervised pretraining stage, False for fine-tuning stage', type=ast.literal_eval, default='False')
parser.add_argument('--mask_patch', help='how many patches to mask (used only for ssl pretraining)', type=int, default=400)
parser.add_argument("--cluster_factor", type=int, default=3, help="mask clutering factor")
parser.add_argument("--epoch_iter", type=int, default=2000, help="for pretraining, how many iterations to verify and save models")

# fine-tuning arguments
parser.add_argument("--pretrained_mdl_path", type=str, default='/home/respiration/SYF/ssast/ssamba_base_400.pth', help="the ssl pretrained models path")
parser.add_argument("--head_lr", type=int, default=3, help="the factor of mlp-head_lr/lr, used in some fine-tuning experiments only")
parser.add_argument("--noise",default='False', help='if augment noise in finetuning', type=ast.literal_eval)
parser.add_argument("--metrics", type=str, default="acc", help="the main evaluation metrics in finetuning", choices=["mAP", "acc"])
parser.add_argument("--lrscheduler_start", default=10, type=int, help="when to start decay in finetuning")
parser.add_argument("--lrscheduler_step", default=5, type=int, help="the number of step to decrease the learning rate in finetuning")
parser.add_argument("--lrscheduler_decay", default=0.5, type=float, help="the learning rate decay ratio in finetuning")
parser.add_argument("--wa", help='if do weight averaging in finetuning', type=ast.literal_eval)
parser.add_argument("--wa_start", type=int, default=16, help="which epoch to start weight averaging in finetuning")
parser.add_argument("--wa_end", type=int, default=30, help="which epoch to end weight averaging in finetuning")
parser.add_argument("--loss", type=str, default="CE", help="the loss function for finetuning, depend on the task", choices=["BCE", "CE"])
parser.add_argument('--use_wandb', action='store_true', help='Enable logging to Weights & Biases')

# vision mamba arguments
parser.add_argument('--patch_size', type=int, default=16)
parser.add_argument('--embed_dim', type=int, default=768)
parser.add_argument('--depth', type=int, default=24)
parser.add_argument('--rms_norm', type=str, choices=['true', 'false'], default='false')
parser.add_argument('--residual_in_fp32', type=str, choices=['true', 'false'], default='false')
parser.add_argument('--fused_add_norm', type=str, choices=['true', 'false'], default='false')
parser.add_argument('--if_rope', type=str, choices=['true', 'false'], default='false')
parser.add_argument('--if_rope_residual', type=str, choices=['true', 'false'], default='false')
parser.add_argument('--bimamba_type', type=str, default='v2')
parser.add_argument('--drop_path_rate', type=float, default=0.1)
parser.add_argument('--stride', type=int, default=16)
parser.add_argument('--channels', type=int, default=1)#1
parser.add_argument('--num_classes', type=int, default=1000)
parser.add_argument('--drop_rate', type=float, default=0.)
parser.add_argument('--norm_epsilon', type=float, default=1e-5)
parser.add_argument('--if_bidirectional', type=str, choices=['true', 'false'], default='true')
parser.add_argument('--final_pool_type', type=str, default='none')
parser.add_argument('--if_abs_pos_embed', type=str, choices=['true', 'false'], default='true')
parser.add_argument('--if_bimamba', type=str, choices=['true', 'false'], default='false')
parser.add_argument('--if_cls_token', type=str, choices=['true', 'false'], default='true')
parser.add_argument('--if_devide_out', type=str, choices=['true', 'false'], default='true')
parser.add_argument('--use_double_cls_token', type=str, choices=['true', 'false'], default='false')
parser.add_argument('--use_middle_cls_token', type=str, choices=['true', 'false'], default='false')

args = parser.parse_args()

vision_mamba_config = {
    'img_size': (args.num_mel_bins, args.target_length),
    'patch_size': args.patch_size,
    'stride': args.stride,
    'embed_dim': args.embed_dim,
    'depth': args.depth,
    'channels': args.channels,
    'num_classes': args.num_classes,
    'drop_rate': args.drop_rate,
    'drop_path_rate': args.drop_path_rate,
    'norm_epsilon': args.norm_epsilon,
    'rms_norm': args.rms_norm,
    'residual_in_fp32': args.residual_in_fp32,
    'fused_add_norm': args.fused_add_norm,
    'if_rope': args.if_rope,
    'if_rope_residual': args.if_rope_residual,
    'bimamba_type': args.bimamba_type,
    'if_bidirectional': args.if_bidirectional,
    'final_pool_type': args.final_pool_type,
    'if_abs_pos_embed': args.if_abs_pos_embed,
    'if_bimamba': args.if_bimamba,
    'if_cls_token': args.if_cls_token,
    'if_devide_out': args.if_devide_out,
    'use_double_cls_token': args.use_double_cls_token,
    'use_middle_cls_token': args.use_middle_cls_token,
}

# # dataset spectrogram mean and std, used to normalize the input
# norm_stats = {'librispeech':[-4.2677393, 4.5689974], 'howto100m':[-4.2677393, 4.5689974], 'audioset':[-4.2677393, 4.5689974], 'esc50':[-6.6268077, 5.358466], 'speechcommands':[-6.845978, 5.5654526]}
# target_length = {'librispeech': 1024, 'howto100m':1024, 'audioset':1024, 'esc50':512, 'speechcommands':128}
# # if add noise for data augmentation, only use for speech commands
# noise = {'librispeech': False, 'howto100m': False, 'audioset': False, 'esc50': False, 'speechcommands':True}

audio_conf = {'num_mel_bins': args.num_mel_bins, 'target_length': args.target_length, 'freqm': args.freqm, 'timem': args.timem, 'mixup': args.mixup, 'dataset': args.dataset,
              'mode':'train', 'mean':args.dataset_mean, 'std':args.dataset_std, 'noise':args.noise}

val_audio_conf = {'num_mel_bins': args.num_mel_bins, 'target_length': args.target_length, 'freqm': 0, 'timem': 0, 'mixup': 0, 'dataset': args.dataset,
                  'mode': 'evaluation', 'mean': args.dataset_mean, 'std': args.dataset_std, 'noise': False}

# if use balanced sampling, note - self-supervised pretraining should not use balance sampling as it implicitly leverages the label information.
if args.bal == 'bal':
    print('balanced sampler is being used')
    samples_weight = np.loadtxt(args.data_train[:-5]+'_weight.csv', delimiter=',')
    sampler = WeightedRandomSampler(samples_weight, len(samples_weight), replacement=True)

    train_loader = torch.utils.data.DataLoader(
        dataloader.AudioDataset(args.data_train, label_csv=args.label_csv, audio_conf=audio_conf),
        batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=False, drop_last=True)
else:
    print('Using ICBHI2017, and balanced sampler is not used')
    args.h, args.w = 1024, 128
    train_transform = [transforms.ToTensor(),
                            SpecAugment(args),
                            transforms.Resize(size=(int(args.h * args.resz), int(args.w * args.resz)))]
    val_transform = [transforms.ToTensor(),
                        transforms.Resize(size=(int(args.h * args.resz), int(args.w * args.resz)))]                        
        # train_transform.append(transforms.Normalize(mean=mean, std=std))
        # val_transform.append(transforms.Normalize(mean=mean, std=std))
        
    train_transform = transforms.Compose(train_transform)
    val_transform = transforms.Compose(val_transform)
    train_loader = torch.utils.data.DataLoader(
        ICBHIDataset(train_flag=True, transform=train_transform, args=args, print_flag=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=False, drop_last=True)
     
#dataset = dataloader.AudioDataset(args.data_train, label_csv=args.label_csv, audio_conf=audio_conf)
dataset = ICBHIDataset(train_flag=True, transform=train_transform, args=args, print_flag=True)
print(f"Dataset size: {len(dataset)}") 
print(f"Number of batches: {len(train_loader)}")
if args.bal == 'other':
    val_loader = torch.utils.data.DataLoader(
        dataloader.AudioDataset(args.data_val, label_csv=args.label_csv, audio_conf=val_audio_conf),
        batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers, pin_memory=False)#False
else:
    val_loader = torch.utils.data.DataLoader(
        ICBHIDataset(train_flag=False, transform=val_transform, args=args, print_flag=True),
        batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers, pin_memory=False)#原本的shuffle=True

print('Now train with {:s} with {:d} training samples, evaluate with {:d} samples'.format(args.dataset, len(train_loader.dataset), len(val_loader.dataset)))

# in the pretraining stage
if 'pretrain' in args.task:
    cluster = (args.num_mel_bins != args.fshape)
    if cluster == True:
        print('The num_mel_bins {:d} and fshape {:d} are different, not masking a typical time frame, using cluster masking.'.format(args.num_mel_bins, args.fshape))
    else:
        print('The num_mel_bins {:d} and fshape {:d} are same, masking a typical time frame, not using cluster masking.'.format(args.num_mel_bins, args.fshape))
    # no label dimension needed as it is self-supervised, fshape=fstride and tshape=tstride
    audio_model = AMBAModel(fshape=args.fshape, tshape=args.tshape, fstride=args.fshape, tstride=args.tshape,
                       input_fdim=args.num_mel_bins, input_tdim=args.target_length, model_size=args.model_size, pretrain_stage=True)
# in the fine-tuning stage
else:
    #test1 = wConv2d(in_channels=8, out_channels=8, kernel_size=3, den=0.7, stride=1, padding=1, groups=1, bias=False)
    audio_model = AMBAModel(label_dim=args.n_class, fshape=args.fshape, tshape=args.tshape, fstride=args.fstride, tstride=args.tstride,
                       input_fdim=args.num_mel_bins, input_tdim=args.target_length, model_size=args.model_size, pretrain_stage=False,
                       load_pretrained_mdl_path=args.pretrained_mdl_path, vision_mamba_config = vision_mamba_config)

if not isinstance(audio_model, torch.nn.DataParallel):
    audio_model = torch.nn.DataParallel(audio_model)

print("\nCreating experiment directory: %s" % args.exp_dir)
if os.path.exists("%s/models" % args.exp_dir) == False:
    os.makedirs("%s/models" % args.exp_dir)
with open("%s/args.pkl" % args.exp_dir, "wb") as f:
    pickle.dump(args, f)

if 'pretrain' not in args.task:
    print('Now starting fine-tuning for {:d} epochs'.format(args.n_epochs))
    train( audio_model, train_loader, val_loader, args)
else:
    print('Now starting self-supervised pretraining for {:d} epochs'.format(args.n_epochs))
    trainmask(audio_model, train_loader, val_loader, args)

# if the dataset has a seperate evaluation set (e.g., speechcommands), then select the model using the validation set and eval on the evaluation set.
# this is only for fine-tuning
# if args.data_eval != None:
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     sd = torch.load(args.exp_dir + '/models/best_audio_model.pth', map_location=device)
#     if not isinstance(audio_model, torch.nn.DataParallel):
#         audio_model = torch.nn.DataParallel(audio_model)
#     audio_model.load_state_dict(sd, strict=False)

#     # best models on the validation set
#     args.loss_fn = torch.nn.BCEWithLogitsLoss()
#     stats, _ = validate(audio_model, val_loader, args, 'valid_set')
#     # note it is NOT mean of class-wise accuracy
#     val_acc = stats[0]['acc']
#     val_mAUC = np.mean([stat['auc'] for stat in stats])
#     print('---------------evaluate on the validation set---------------')
#     print("Accuracy: {:.6f}".format(val_acc))
#     print("AUC: {:.6f}".format(val_mAUC))

#     # test the models on the evaluation set
#     eval_loader = torch.utils.data.DataLoader(
#         dataloader.AudioDataset(args.data_eval, label_csv=args.label_csv, audio_conf=val_audio_conf),
#         batch_size=args.batch_size*2, shuffle=False, num_workers=args.num_workers, pin_memory=True)
#     stats, _ = validate(audio_model, eval_loader, args, 'eval_set')
#     eval_acc = stats[0]['acc']
#     eval_mAUC = np.mean([stat['auc'] for stat in stats])
#     print('---------------evaluate on the test set---------------')
#     print("Accuracy: {:.6f}".format(eval_acc))
#     print("AUC: {:.6f}".format(eval_mAUC))
#     np.savetxt(args.exp_dir + '/eval_result.csv', [val_acc, val_mAUC, eval_acc, eval_mAUC])

