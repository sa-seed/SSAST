import argparse

parser = argparse.ArgumentParser()

#Generic
parser.add_argument("--method", type=str, default='sl') #method in ['sl','scl','hybrid']
parser.add_argument("--mscl", action='store_true') #use scl on metadata + scl on class
parser.add_argument("--device", type=str, default="cuda:1") #device to train on
parser.add_argument("--workers", type=int, default=3) #number of workers
parser.add_argument("--bs", type=int, default=32) #batch size
parser.add_argument("--epochs", type=int, default=20) #nb of epoches
parser.add_argument("--epochs2", type=int, default=50) #nb of epoches for linear classifier of scl and hybrid

#Model python main.py
# parser.add_argument("--backbone", type=str, default='cnn6') #['cnn6','cnn10','cnn14]
parser.add_argument("--n_class", type=int, default=5, help="number of classes", choices=[2, 7, 3, 5])
parser.add_argument("--fstride", type=int, default=16, help="soft split freq stride, overlap=patch_size-stride", choices=[16, 128])
parser.add_argument("--tstride", type=int, default=16, help="soft split time stride, overlap=patch_size-stride", choices=[16, 2])
parser.add_argument("--fshape", type=int, default=16, help="shape of patch on the frequency dimension", choices=[16, 128])
parser.add_argument("--tshape", type=int, default=16, help="shape of patch on the time dimension", choices=[16, 2])
parser.add_argument("--num_mel_bins", type=int, default=128, help="number of input mel bins")
parser.add_argument("--target_length", type=int,default=1024, help="the input length in frames")
parser.add_argument('--model_size', help='the size of AST models', type=str, default='base')
parser.add_argument("--pretrained_mdl_path", type=str, default='/home/respiration/SYF/ssast/ssamba_base_400.pth', help="the ssl pretrained models path")
parser.add_argument("--task", type=str, default='ft_avgtok', help="pretraining or fine-tuning task", choices=["ft_avgtok", "ft_cls", "pretrain_mpc", "pretrain_mpg", "pretrain_joint"])
parser.add_argument("--dropout", action='store_true') #whether to activate
parser.add_argument("--scratch", action='store_true') #train from scratch
parser.add_argument("--weightspath", type=str, default='panns') #path to cnn6, cnn10 and cnn14 weights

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
parser.add_argument('--channels', type=int, default=1)
parser.add_argument('--num_classes', type=int, default=1000)
parser.add_argument('--drop_rate', type=float, default=0)
parser.add_argument('--norm_epsilon', type=float, default=1e-5)
parser.add_argument('--if_bidirectional', type=str, choices=['true', 'false'], default='true')
parser.add_argument('--final_pool_type', type=str, default='none')
parser.add_argument('--if_abs_pos_embed', type=str, choices=['true', 'false'], default='true')
parser.add_argument('--if_bimamba', type=str, choices=['true', 'false'], default='false')
parser.add_argument('--if_cls_token', type=str, choices=['true', 'false'], default='true')
parser.add_argument('--if_devide_out', type=str, choices=['true', 'false'], default='true')
parser.add_argument('--use_double_cls_token', type=str, choices=['true', 'false'], default='false')
parser.add_argument('--use_middle_cls_token', type=str, choices=['true', 'false'], default='false')

#Data
parser.add_argument("--dataset", type=str, default='SPRS') # which dataset to use ['ICBHI', 'SPRS']
parser.add_argument("--mode", type=str, default='inter') # for SPRS dataset, there are two test splits ['inter', 'intra']
parser.add_argument("--datapath", type=str, default='/home/respiration/SYF/m2d-master/m2d-master/app/icbhi_sprs/data/sprs_dataset/sprsound') # path of the dataset files
parser.add_argument("--metadata", type=str, default='/home/respiration/SYF/m2d-master/m2d-master/app/icbhi_sprs/data/sprs_dataset/metadata.csv') #metadata file
parser.add_argument("--metalabel", type=str, default='sa') #meta label used for mscl, 's' stands for sex, 'a' for age, and 'c' for respiratory class
parser.add_argument("--samplerate", type=int, default=16000) #sampling rate
parser.add_argument("--duration", type=int, default=8) #max duration of audio for train/test
parser.add_argument("--pad", type=str, default='circular') #audio padding in ['zero','circular']
parser.add_argument("--noweights", action='store_true') #remove class weights for cross entropy

#Optimizer
parser.add_argument("--wd", type=float, default=5e-5) #weight decay 63.37 5e-5
parser.add_argument("--lr", type=float, default=5e-5) #learning rate
parser.add_argument("--lr2", type=float, default=1e-1) #learning rate for linear eval

#Data Augmentation
parser.add_argument("--freqmask", type=int, default=20) #frequency mask size for spectrogram
parser.add_argument("--freqstripes", type=int, default=2) #frequency stripes for spectrogram
parser.add_argument("--timemask", type=int, default=40) #time mask size for spectrogram
parser.add_argument("--timestripes", type=int, default=2) #time stripes for spectrogram

#Parameter
parser.add_argument("--tau", type=float, default=0.06) #temperature for nt xent loss
parser.add_argument("--alpha", type=float, default=0.5) #tradeoff between cross entropy and nt xent
parser.add_argument("--lam", type=float, default=0.75) #tradeoff between scl label and scl metadata



#args = parser.parse_args()

args = parser.parse_args(args=[])