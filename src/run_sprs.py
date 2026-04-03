import torch
import numpy as np
import random
import torch.nn as nn
from torchaudio import transforms as T
import torch.nn.functional as F
import config
from augmentations import SpecAugment
from ce_mul import train_ce_2
from ce import train_ce_1
from dataset_wav_11 import SPRS11
from dataset_wav_12 import SPRS12
from dataset_wav_21 import SPRS21
from dataset_wav_22 import SPRS22
# from model.htsat import HTSAT_Swin_Transformer
from utils import Normalize, Standardize
from args import args
from losses import SupConLoss
import time
from models.ast_models import ASTModel
from models.all_model import AMBAModel
import torchvision
 

METHOD = args.method
if args.dataset == 'ICBHI': #for cross entropy
    DEFAULT_NUM_CLASSES = 4
elif args.dataset == 'SPRS':
    DEFAULT_NUM_CLASSES = 7
DEFAULT_OUT_DIM = 128 #for ssl embedding space dimension
DEFAULT_NFFT = 1024
DEFAULT_NMELS = 64
DEFAULT_WIN_LENGTH = 1024
DEFAULT_HOP_LENGTH = 323
DEFAULT_FMIN = 50
DEFAULT_FMAX = 8000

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

# Model definition
# model=  ASTModel(
#         label_dim=args.n_class,
#         fshape=args.fshape, 
#         tshape=args.tshape, 
#         fstride=args.fstride, 
#         tstride=args.tstride,
#         input_fdim=args.num_mel_bins, 
#         input_tdim=args.target_length, 
#         model_size=args.model_size, 
#         pretrain_stage=False,
#         load_pretrained_mdl_path=args.pretrained_mdl_path,
#         use_cbam=True  
#     ).to(args.device)
model=  AMBAModel(
        label_dim=args.n_class,
        fshape=args.fshape, 
        tshape=args.tshape, 
        fstride=args.fstride, 
        tstride=args.tstride,
        input_fdim=args.num_mel_bins, 
        input_tdim=args.target_length, 
        model_size=args.model_size, 
        pretrain_stage=False,
        load_pretrained_mdl_path=args.pretrained_mdl_path,
        vision_mamba_config=vision_mamba_config, 
        use_cbam=True  
    ).to(args.device)


# Spectrogram definition
melspec = T.MelSpectrogram(n_fft=DEFAULT_NFFT, n_mels=DEFAULT_NMELS, win_length=DEFAULT_WIN_LENGTH, hop_length=DEFAULT_HOP_LENGTH, f_min=DEFAULT_FMIN, f_max=DEFAULT_FMAX).to(args.device)
normalize = Normalize()
melspec = torch.nn.Sequential(melspec, normalize)
standardize = Standardize(device=args.device)
Resize = torchvision.transforms.Resize(size=(1024,128))
# Data transformations
specaug = SpecAugment(freq_mask=args.freqmask, time_mask=args.timemask, freq_stripes=args.freqstripes, time_stripes=args.timestripes).to(args.device)
train_transform = nn.Sequential(melspec, specaug, standardize,Resize)
val_transform = nn.Sequential(melspec, standardize, Resize)

# Dataset and dataloaders
if args.dataset == 'SPRS':
    train_ds = SPRS22(data_path=args.datapath, metadatafile=args.metadata, duration=args.duration, split='train', device=args.device, samplerate=args.samplerate, pad_type=args.pad)
    if args.mode == 'intra':
        val_ds = SPRS22(data_path=args.datapath, metadatafile=args.metadata, duration=args.duration, split='intra_test', device=args.device, samplerate=args.samplerate, pad_type=args.pad)
    elif args.mode == 'inter':
        val_ds = SPRS22(data_path=args.datapath, metadatafile=args.metadata, duration=args.duration, split='inter_test', device=args.device, samplerate=args.samplerate, pad_type=args.pad)
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=16, shuffle=False)

### Optimizer
optimizer = torch.optim.Adam(list(model.parameters()) , lr=args.lr, weight_decay=args.wd)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-6) 

if args.dataset == 'ICBHI':
    if args.noweights:
        criterion_ce = nn.CrossEntropyLoss()  
    else:
        weights = torch.tensor([1303, 126, 248, 95,99], dtype=torch.float32) #N_COUNT, C_COUNT, W_COUNT, B_COUNT = 2063, 1215, 501, 363 for trainset
        weights = weights / weights.sum()
        weights = 1.0 / weights
        weights = weights / weights.sum()
        weights = weights.to(args.device)    
        #criterion_ce = nn.CrossEntropyLoss(weight=weights)
        criterion_ce = nn.CrossEntropyLoss()
        print('===========================================================================================')
else:
    if args.noweights:
        criterion_ce = nn.CrossEntropyLoss()
    else:  
        # weights = torch.tensor([5159, 912, 452, 49, 30, 39, 15], dtype=torch.float32) #N_COUNT, C_COUNT, W_COUNT, B_COUNT = 2063, 1215, 501, 363 for trainset
        # #weights = torch.tensor([1303, 126, 248, 95,99], dtype=torch.float32) #N_COUNT, C_COUNT, W_COUNT, B_COUNT = 2063, 1215, 501, 363 for trainset
        # weights = weights / weights.sum()
        # weights = 1.0 / weights
        # weights = weights / weights.sum()
        # weights = weights.to(args.device)  
        criterion_ce = nn.CrossEntropyLoss()

if METHOD == 'sl':
    # criterion_mml=nn.MultiMarginLoss()
    # criterion_sl=SupConLoss(temperature=args.tau, device=args.device)
    # criterion=[criterion_mml,criterion_ce,criterion_sl]
    #criterion=ClassBalancedLoss()
    criterion = nn.CrossEntropyLoss()
    history = train_ce_2(model, train_loader, val_loader, train_transform, val_transform, criterion, optimizer, args.epochs, scheduler, args.n_class)
    #history = train_ce(model, train_loader, val_loader, train_transform, val_transform, criterion_ce, optimizer, args.epochs, scheduler)
    del model


