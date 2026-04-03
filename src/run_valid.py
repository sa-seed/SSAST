from torchvision import transforms
import argparse
import os
import ast
import pickle
import sys
import time
import torch
from util_icbhi.augmentation import SpecAugment
from torch.utils.data import WeightedRandomSampler
basepath = os.path.dirname(os.path.dirname(sys.path[0]))
sys.path.append(basepath)
import dataloader
from models import ASTModel
import numpy as np
from traintest import validate  # 仅保留验证函数
# 移除train和trainmask的导入（如果不需要）
# from traintest import train
# from traintest_mask import trainmask
import sys
import wandb
from util_icbhi.icbhi_dataset import ICBHIDataset

print("I am process %s, running on %s: starting (%s)" % (os.getpid(), os.uname()[1], time.asctime()))

# 解析命令行参数
parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
# 数据相关参数（保持不变）
parser.add_argument("--data-train", type=str, default='/home/respir81ation/Desktop/WJK/train_dataset.json', help="training data json")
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

# ICBHI数据集增强参数（保持不变）
parser.add_argument('--data_folder', type=str, default='/home/respiration/SYF/m2d-master/m2d-master/app/icbhi_sprs/data/icbhi_prs_dataset')#/home/respiration/Desktop/WJK/MVST-main/data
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

# 实验和模型参数（保持不变）
parser.add_argument("--exp-dir", type=str, default="/home/respiration/SYF/ssast/src/exp", help="directory to dump experiments")
parser.add_argument('--lr', '--learning-rate', default=0.00005, type=float, metavar='LR', help='initial learning rate')
parser.add_argument('--warmup', help='if use warmup learning rate scheduler', type=ast.literal_eval, default='True')
parser.add_argument("--optim", type=str, default="adam", help="training optimizer", choices=["sgd", "adam"])
parser.add_argument('-b', '--batch-size', default=16, type=int, metavar='N', help='mini-batch size')
parser.add_argument('-w', '--num-workers', default=16, type=int, metavar='NW', help='# of workers for dataloading (default: 32)')
parser.add_argument("--n-epochs", type=int, default=15, help="number of maximum training epochs")
parser.add_argument("--lr_patience", type=int, default=1, help="how many epoch to wait to reduce lr if mAP doesn't improve")
parser.add_argument('--adaptschedule', help='if use adaptive scheduler ', type=ast.literal_eval, default='False')
parser.add_argument("--n-print-steps", type=int, default=100, help="number of steps to print statistics")
parser.add_argument('--save_model', default='False',help='save the models or not', type=ast.literal_eval)
parser.add_argument('--freqm', help='frequency mask max length', type=int, default=48)
parser.add_argument('--timem', help='time mask max length', type=int, default=192)
parser.add_argument("--mixup", type=float, default=0.5, help="how many (0-1) samples need to be mixup during training")
parser.add_argument("--bal", type=str, default=None, help="use balanced sampling or not")
parser.add_argument("--fstride", type=int,default=16, help="soft split freq stride, overlap=patch_size-stride")
parser.add_argument("--tstride", type=int,default=16,help="soft split time stride, overlap=patch_size-stride")
parser.add_argument("--fshape", type=int,default=16, help="shape of patch on the frequency dimension")
parser.add_argument("--tshape", type=int,default=16, help="shape of patch on the time dimension")
parser.add_argument('--model_size', help='the size of AST models', type=str, default='base')
parser.add_argument("--task", type=str, default='ft_avgtok', help="pretraining or fine-tuning task", choices=["ft_avgtok", "ft_cls", "pretrain_mpc", "pretrain_mpg", "pretrain_joint"])
parser.add_argument('--mask_patch', help='how many patches to mask (used only for ssl pretraining)', type=int, default=400)
parser.add_argument("--cluster_factor", type=int, default=3, help="mask clutering factor")
parser.add_argument("--epoch_iter", type=int, default=2000, help="for pretraining, how many iterations to verify and save models")
parser.add_argument("--pretrained_mdl_path", type=str, default='/home/respiration/SYF/ssast/src/exp/icbhi_model/best_audio_model.pth', help="the ssl pretrained models path")  # 关键：预训练模型路径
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

# Vision Mamba参数（保持不变）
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
parser.add_argument('--channels', type=int, default=1)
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

# 初始化wandb（如果需要）
if args.use_wandb:
    project_name = "amba_final"
    if args.dataset == "esc50":
        project_name = "amba_esc"
    elif args.dataset == "audioset":
        project_name = "amba_as"
    wandb.init(project=project_name, config=args)

# 转换字符串参数为布尔值
args.rms_norm = args.rms_norm == 'true'
args.residual_in_fp32 = args.residual_in_fp32 == 'true'
args.fused_add_norm = args.fused_add_norm == 'true'
args.if_rope = args.if_rope == 'true'
args.if_rope_residual = args.if_rope_residual == 'true'
args.if_bidirectional = args.if_bidirectional == 'true'
args.if_abs_pos_embed = args.if_abs_pos_embed == 'true'
args.if_bimamba = args.if_bimamba == 'true'
args.if_cls_token = args.if_cls_token == 'true'
args.if_devide_out = args.if_devide_out == 'true'
args.use_double_cls_token = args.use_double_cls_token == 'true'
args.use_middle_cls_token = args.use_middle_cls_token == 'true'

# 配置验证数据的参数（关闭数据增强）
val_audio_conf = {
    'num_mel_bins': args.num_mel_bins, 
    'target_length': args.target_length, 
    'freqm': 0,  # 验证时不使用频率掩码
    'timem': 0,  # 验证时不使用时间掩码
    'mixup': 0,  # 验证时不使用mixup
    'dataset': args.dataset,
    'mode': 'evaluation', 
    'mean': args.dataset_mean, 
    'std': args.dataset_std, 
    'noise': False  # 验证时不添加噪声
}

# 准备验证数据集加载器（ICBHI数据集）
args.h, args.w = 1024, 128  #  spectrogram的尺寸
val_transform = [
    transforms.ToTensor(),
    transforms.Resize(size=(int(args.h * args.resz), int(args.w * args.resz)))  # 调整尺寸
]
val_transform = transforms.Compose(val_transform)

# 初始化验证集加载器
val_loader = torch.utils.data.DataLoader(
    ICBHIDataset(train_flag=False, transform=val_transform, args=args, print_flag=True),
    batch_size=args.batch_size * 2, 
    shuffle=False,  # 验证时不打乱数据
    num_workers=args.num_workers, 
    pin_memory=False
)
print(f'验证集样本数: {len(val_loader.dataset)}, 批次数量: {len(val_loader)}')

# 配置Vision Mamba模型参数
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

# ====================== 修改模型加载逻辑 ======================
# 1. 先初始化模型，不加载预训练权重（load_pretrained_mdl_path设为None）
# audio_model = AMBAModel(
#     label_dim=args.n_class, 
#     fshape=args.fshape, 
#     tshape=args.tshape, 
#     fstride=args.fstride, 
#     tstride=args.tstride,
#     input_fdim=args.num_mel_bins, 
#     input_tdim=args.target_length, 
#     model_size=args.model_size, 
#     pretrain_stage=False,
#     load_pretrained_mdl_path=args.pretrained_mdl_path,  # 传入路径，通过检查
#     vision_mamba_config=vision_mamba_config
# )
audio_model = ASTModel(
    label_dim=args.n_class, 
    fshape=args.fshape, 
    tshape=args.tshape, 
    fstride=args.fstride, 
    tstride=args.tstride,
    input_fdim=args.num_mel_bins, 
    input_tdim=args.target_length, 
    model_size=args.model_size, 
    pretrain_stage=False,
    load_pretrained_mdl_path=args.pretrained_mdl_path)


# 2. 手动加载并处理权重（覆盖默认加载）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pretrained_dict = torch.load(args.pretrained_mdl_path, map_location=device)

# 处理参数名（去掉可能的module.前缀）
new_pretrained_dict = {}
for k, v in pretrained_dict.items():
    if k.startswith('module.'):
        new_k = k[7:]
        new_pretrained_dict[new_k] = v
    else:
        new_pretrained_dict[k] = v

# 加载处理后的权重
audio_model.load_state_dict(new_pretrained_dict, strict=False)

# 3. 用DataParallel包装模型（如果需要）
if not isinstance(audio_model, torch.nn.DataParallel):
    audio_model = torch.nn.DataParallel(audio_model)

audio_model = audio_model.to(device)
audio_model.eval()

# 在验证集上评估模型
print("\n开始在验证集上评估模型...")
with torch.no_grad():  # 关闭梯度计算，加速验证并节省内存
    # 调用验证函数，获取指标（如准确率、AUC等）
    stats, _ , _ , _ = validate(
        audio_model=audio_model, 
        val_loader=val_loader, 
        args=args, 
        epoch=20  # 标记为验证集评估
    )

# 解析并打印验证结果
#val_acc = stats[0]['acc']  # 准确率
#val_mAUC = np.mean([stat['auc'] for stat in stats])  # 平均AUC
print("\n===== 验证集评估结果 =====")
#print(f"准确率 (Accuracy): {val_acc:.4f}")
#print(f"平均AUC (mAUC): {val_mAUC:.4f}")

# 如果使用wandb，记录结果
# if args.use_wandb:
#     wandb.log({"val_accuracy": val_acc, "val_mAUC": val_mAUC})

# 保存验证结果到文件
result_path = os.path.join(args.exp_dir, "validation_results.txt")
# with open(result_path, "w") as f:
#     #f.write(f"验证集准确率: {val_acc:.4f}\n")
#     f.write(f"验证集平均AUC: {val_mAUC:.4f}\n")
print(f"\n验证结果已保存到: {result_path}")