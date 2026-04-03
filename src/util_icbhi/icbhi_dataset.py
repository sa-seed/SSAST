# import os
# import random
# import numpy as np
# import time
# import torch
# from torch import nn
# from torch.utils.data import Dataset
# from copy import deepcopy
# from PIL import Image

# from .icbhi_util import get_annotations, generate_fbank, get_individual_cycles_torchaudio, cut_pad_sample_torchaudio
# from .augmentation import augment_raw_audio
# import matplotlib.pyplot as plt
# from pathlib import Path
# from nnAudio.Spectrogram import CQT, Gammatonegram

# class LearnableFusionModule(nn.Module):
#     def __init__(self, feature_dim=128, num_modalities=3):
#         super(LearnableFusionModule, self).__init__()
#         # 为每个模态创建权重
#         self.attention_weights = nn.Parameter(torch.ones(num_modalities, requires_grad=True))
#         # 归一化函数
#         self.softmax = nn.Softmax(dim=0)
        
#         # 可学习的特征转换层
#         self.transform_layers = nn.ModuleList([
#             nn.Sequential(
#                 nn.Conv2d(1, 16, kernel_size=3, padding=1),
#                 nn.ReLU(),
#                 nn.AdaptiveAvgPool2d((feature_dim, feature_dim)),
#                 nn.Conv2d(16, 1, kernel_size=1)
#             )
#             for _ in range(num_modalities)
#         ])
        
#         # 最终融合层
#         self.fusion_layer = nn.Sequential(
#             nn.Conv2d(1, 32, kernel_size=3, padding=1),
#             nn.ReLU(),
#             nn.Conv2d(32, 1, kernel_size=3, padding=1)
#         )
        
#     def forward(self, modalities):
#         # 应用特征转换
#         transformed_modalities = []
#         for i, modality in enumerate(modalities):
#             if modality is None:  # 处理增强时可能的None值
#                 transformed_modalities.append(torch.zeros_like(modalities[0]))
#             else:
#                 # 确保输入维度正确 (B, C, H, W)
#                 if len(modality.shape) == 3:
#                     modality = modality.unsqueeze(0)  # 添加批次维度
#                 if modality.shape[1] != 1:
#                     modality = modality.mean(dim=1, keepdim=True)  # 转为单通道
#                 transformed = self.transform_layers[i](modality)
#                 transformed_modalities.append(transformed)
        
#         # 计算注意力权重
#         weights = self.softmax(self.attention_weights)
        
#         # 加权融合
#         fused = torch.zeros_like(transformed_modalities[0])
#         for i, modality in enumerate(transformed_modalities):
#             fused += weights[i] * modality
        
#         # 最终融合处理
#         fused = self.fusion_layer(fused)
        
#         return fused.squeeze(0)  # 移除批次维度

# class ICBHIDataset(Dataset):
#     def __init__(self, train_flag, transform, args, print_flag=True, mean_std=False):
#         data_folder = os.path.join(args.data_folder, 'icbhi_dataset/ICBHI_final_database')
#         test_fold = 'official'
        
#         self.data_folder = data_folder
#         self.train_flag = train_flag
#         self.split = 'train' if train_flag else 'test'
#         self.transform = transform
#         self.args = args
#         self.mean_std = mean_std
#         self.cls_list = ['normal', 'crackle', 'wheeze', 'both']
#         # parameters for spectrograms
#         self.sample_rate = 16000
#         self.desired_length = 8
#         self.pad_types = 'repeat'
#         self.nfft = 1024
#         self.hop = self.nfft // 2
#         self.n_mels = 128
#         self.f_min = 50
#         self.f_max = 2000

#         self.raw_augment = 0
#         filenames = os.listdir(data_folder)
#         filenames = set([f.strip().split('.')[0] for f in filenames if '.wav' in f or '.txt' in f])
#         filenames = sorted(filenames)

#         patient_dict = {}
#         indices = [i for i, file in enumerate(filenames)]
#         random.Random(1).shuffle(indices)  # random.shuffle(indices)#
#         train_size = int(len(indices) * 0.6)
#         train_idx = indices[:train_size]
#         test_idx = indices[train_size:]
#         train_files = [filenames[i] for i in train_idx]
#         test_files = [filenames[i] for i in test_idx]
#         for f in train_files:
#             if train_flag:
#                 patient_dict[f] = 'train'
#         for f in test_files:
#             if not train_flag:
#                 patient_dict[f] = 'test'

#         if print_flag:
#             print('*' * 20)
#             print('Train and test 60-40% split with test_fold {}'.format(test_fold))
#             print('File number in {} dataset: {}'.format(self.split, len(patient_dict)))

#         annotation_dict = get_annotations(args, data_folder)

#         self.filenames = []
#         for f in filenames:
#             idx = f.split('_')[0] if test_fold in ['0', '1', '2', '3', '4'] else f
#             if -1 >= 0:
#                 if idx in patient_dict and self.file_to_device[f] == -1:
#                     self.filenames.append(f)
#             else:
#                 if idx in patient_dict:
#                     self.filenames.append(f)
        
#         self.audio_data = []
#         self.labels = []

#         if print_flag:
#             print('*' * 20)  
#             print("Extracting individual breathing cycles..")

#         self.cycle_list = []
#         self.filename_to_label = {}
#         self.classwise_cycle_list = [[] for _ in range(4)]
#         self.filenames.sort()

#         for idx, filename in enumerate(self.filenames):
#             self.filename_to_label[filename] = []
#             sample_data = get_individual_cycles_torchaudio(args, annotation_dict[filename], data_folder, filename, 16000, 4)
#             cycles_with_labels = [(data[0], data[1]) for data in sample_data]
#             self.cycle_list.extend(cycles_with_labels)
#             for d in cycles_with_labels:
#                 # {filename: [label for cycle 1, ...]}
#                 self.filename_to_label[filename].append(d[1])
#                 self.classwise_cycle_list[d[1]].append(d)
                
#         for sample in self.cycle_list:
#             self.audio_data.append(sample)

#         self.class_nums = np.zeros(4)
#         for sample in self.audio_data:
#             self.class_nums[sample[1]] += 1
#             self.labels.append(sample[1])
#         self.class_ratio = self.class_nums / sum(self.class_nums) * 100
        
#         if print_flag:
#             print('[Preprocessed {} dataset information]'.format(self.split))
#             print('total number of audio data: {}'.format(len(self.audio_data)))
#             for i, (n, p) in enumerate(zip(self.class_nums, self.class_ratio)):
#                 print('Class {} {:<9}: {:<4} ({:.1f}%)'.format(i, '('+self.cls_list[i]+')', int(n), p))    
        
#         self.audio_images = []
#         for index in range(len(self.audio_data)):
#             audio, label = self.audio_data[index][0], self.audio_data[index][1]

#             audio_image = []
#             for aug_idx in range(self.raw_augment+1): 
#                 if aug_idx > 0:
#                     if self.train_flag and not mean_std:
#                         audio = augment_raw_audio(audio, self.sample_rate, self.args)
#                         audio = cut_pad_sample_torchaudio(torch.tensor(audio), args)
#                     else:
#                         # 保留所有模态的None值
#                         audio_image.append([None, None, None])
#                         continue
                
#                 # Generate Mel-Spectrogram
#                 mel_image = generate_fbank(audio, self.sample_rate, n_mels=self.n_mels)
                
#                 # Generate CQT
#                 cqt_transform = CQT(
#                     sr=self.sample_rate,
#                     hop_length=self.hop,
#                     fmin=self.f_min,
#                     fmax=self.f_max,
#                     n_bins=self.n_mels,
#                     output_format='Magnitude'
#                 )
#                 cqt_image = cqt_transform(torch.tensor(audio))
#                 cqt_image = cqt_image.squeeze().numpy()
                
#                 # Generate Gammatone-Spectrogram
#                 gammatone_transform = Gammatonegram(
#                     sr=self.sample_rate,
#                     n_fft=self.nfft,
#                     hop_length=self.hop,
#                     n_bins=self.n_mels,
#                     fmin=self.f_min,
#                     fmax=self.f_max,
#                     trainable_bins=False
#                 )
#                 gammatone_image = gammatone_transform(torch.tensor(audio))
#                 gammatone_image = gammatone_image.squeeze().numpy()
                
#                 # 存储三种模态的特征
#                 audio_image.append([mel_image, cqt_image, gammatone_image])
            
#             self.audio_images.append((audio_image, label))

#         # 假设所有图像尺寸相同，获取尺寸信息
#         if self.audio_images[0][0][0][0] is not None:
#             self.h, self.w = self.audio_images[0][0][0][0].shape[:2]
#         else:
#             # 如果第一个样本是None，找到第一个非None样本获取尺寸
#             for i in range(len(self.audio_images)):
#                 for aug in self.audio_images[i][0]:
#                     if any(m is not None for m in aug):
#                         for m in aug:
#                             if m is not None:
#                                 self.h, self.w = m.shape[:2]
#                                 break
#                         break
#                 if hasattr(self, 'h'):
#                     break

#     def __getitem__(self, index):
#         audio_images, label = self.audio_images[index][0], self.audio_images[index][1]

#         if self.raw_augment and self.train_flag and not self.mean_std:
#             aug_idx = random.randint(0, self.raw_augment)
#             audio_image = audio_images[aug_idx]
#         else:
#             audio_image = audio_images[0]
        
#         # 对每种模态应用变换
#         transformed_modalities = []
#         for modality in audio_image:
#             if modality is None:
#                 # 创建一个占位张量，而不是None
#                 placeholder = torch.zeros(self.h, self.w)
#                 transformed_modalities.append(placeholder)
#             else:
#                 # 确保在应用变换前是 numpy 数组
#                 if isinstance(modality, torch.Tensor):
#                     modality = modality.numpy()
                
#                 # 应用变换
#                 if self.transform is not None:
#                     modality = self.transform(modality)
                
#                 # 如果变换后是 PIL 图像，转回张量
#                 if isinstance(modality, Image.Image):
#                     from torchvision.transforms.functional import to_tensor
#                     modality = to_tensor(modality)
                
#                 # 确保张量是正确的形状
#                 if len(modality.shape) == 2:
#                     modality = modality.unsqueeze(0)  # 添加通道维度
                
#                 transformed_modalities.append(modality)
        
#         # 将三种模态堆叠成一个张量
#         # 注意：这里假设三种模态具有相同的尺寸
#         try:
#             # 尝试将所有模态连接成一个张量
#             if all(m is not None for m in transformed_modalities):
#                 # 确保所有模态都是相同的形状
#                 transformed_modalities = [m.float() for m in transformed_modalities]
#                 # 如果模态尺寸不同，可能需要调整
#                 audio_input = torch.cat(transformed_modalities, dim=0)  # 沿通道维度连接
#             else:
#                 # 如果有None值，使用占位符
#                 audio_input = torch.zeros(3, self.h, self.w)  # 假设3个通道
#         except:
#             # 作为后备，返回列表并在训练循环中处理
#             audio_input = transformed_modalities

#     def __len__(self):
#         return len(self.audio_data)


import os
import random
import numpy as np
import time
import torch
from torch.utils.data import Dataset
from copy import deepcopy
from PIL import Image

from .icbhi_util import get_annotations, generate_fbank, get_individual_cycles_torchaudio, cut_pad_sample_torchaudio
from .augmentation import augment_raw_audio
import matplotlib.pyplot as plt
from pathlib import Path


class ICBHIDataset(Dataset):
    def __init__(self, train_flag, transform, args, print_flag=True, mean_std=False):
        data_folder = os.path.join(args.data_folder, 'ICBHI_final_database')#icbhi_dataset/ICBHI_final_database
        test_fold = 'official'
        
        self.data_folder = data_folder
        self.train_flag = train_flag
        self.split = 'train' if train_flag else 'test'
        self.transform = transform
        self.args = args
        self.mean_std = mean_std
        self.cls_list = ['normal', 'crackle', 'wheeze', 'both']
        # parameters for spectrograms
        self.sample_rate = 16000
        self.desired_length = 8
        self.pad_types = 'repeat'
        self.nfft = 1024
        self.hop = self.nfft // 2
        self.n_mels = 128
        self.f_min = 50
        self.f_max = 2000

        self.raw_augment = 0
        filenames = os.listdir(data_folder)
        filenames =set([f.strip().split('.')[0] for f in filenames if '.wav' in f or '.txt' in f])
        filenames = sorted(filenames)

        patient_dict = {}
        indices = [i for i, file in enumerate(filenames)]
        random.Random(1).shuffle(indices)#random.shuffle(indices)#
        train_size = int(len(indices) * 0.4)
        train_idx = indices[:train_size]
        test_idx = indices[train_size:]
        train_files = [filenames[i] for i in train_idx]
        test_files = [filenames[i] for i in test_idx]
        for f in train_files:
            if train_flag:
                patient_dict[f] = 'train'
        for f in test_files:
            if not train_flag:
                patient_dict[f] = 'test'

        if print_flag:
            print('*' * 20)
            print('Train and test 60-40% split with test_fold {}'.format(test_fold))
            print('File number in {} dataset: {}'.format(self.split, len(patient_dict)))

        annotation_dict = get_annotations(args, data_folder)

        self.filenames = []
        for f in filenames:
            idx = f.split('_')[0] if test_fold in ['0', '1', '2', '3', '4'] else f
            if -1 >= 0:
                if idx in patient_dict and self.file_to_device[f] == -1:
                    self.filenames.append(f)
            else:
                if idx in patient_dict:
                    self.filenames.append(f)
        
        self.audio_data = []
        self.labels = []

        if print_flag:
            print('*' * 20)  
            print("Extracting individual breathing cycles..")

        self.cycle_list = []
        self.filename_to_label = {}
        self.classwise_cycle_list = [[] for _ in range(4)]
        self.filenames.sort()

        for idx, filename in enumerate(self.filenames):
            self.filename_to_label[filename] = []
            sample_data = get_individual_cycles_torchaudio(args, annotation_dict[filename], data_folder, filename, 16000, 4)
            # print(f"Processing {filename}: {len(sample_data)} cycles")
            # for i, data in enumerate(sample_data):
            #     print(f"  Cycle {i}: data[1] (label) = {data[1]}, type = {type(data[1])}")
            cycles_with_labels = [(data[0], data[1]) for data in sample_data]
            self.cycle_list.extend(cycles_with_labels)
            for d in cycles_with_labels:
                # {filename: [label for cycle 1, ...]}
                self.filename_to_label[filename].append(d[1])
                self.classwise_cycle_list[d[1]].append(d)
                
        for sample in self.cycle_list:
            self.audio_data.append(sample)

        self.class_nums = np.zeros(4)
        for sample in self.audio_data:
            self.class_nums[sample[1]] += 1
            self.labels.append(sample[1])
        self.class_ratio = self.class_nums / sum(self.class_nums) * 100
        
        if print_flag:
            print('[Preprocessed {} dataset information]'.format(self.split))
            print('total number of audio data: {}'.format(len(self.audio_data)))
            for i, (n, p) in enumerate(zip(self.class_nums, self.class_ratio)):
                print('Class {} {:<9}: {:<4} ({:.1f}%)'.format(i, '('+self.cls_list[i]+')', int(n), p))    
        
        self.audio_images = []
        for index in range(len(self.audio_data)):
            audio, label = self.audio_data[index][0], self.audio_data[index][1]

            audio_image = []
            for aug_idx in range(self.raw_augment+1): 
                if aug_idx > 0:
                    if self.train_flag and not mean_std:
                        audio = augment_raw_audio(audio, self.sample_rate, self.args)
                        audio = cut_pad_sample_torchaudio(torch.tensor(audio), args)
                    else:
                        audio_image.append(None)
                        continue
                
                image = generate_fbank(audio, self.sample_rate, n_mels=self.n_mels)
                audio_image.append(image)
            self.audio_images.append((audio_image, label))

        self.h, self.w, _ = self.audio_images[0][0][0].shape

    def __getitem__(self, index):
        audio_images, label = self.audio_images[index][0], self.audio_images[index][1]

        if self.raw_augment and self.train_flag and not self.mean_std:
            aug_idx = random.randint(0, self.raw_augment)
            audio_image = audio_images[aug_idx]
        else:
            audio_image = audio_images[0]
        
        if self.transform is not None:
            audio_image = self.transform(audio_image)
        
        return audio_image, label

    def __len__(self):
        return len(self.audio_data)