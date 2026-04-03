import os
import torch
import torchaudio
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from icbhi_util import augment_raw_audio, cut_pad_sample_torchaudio, generate_fbank

class InferenceDataset(Dataset):
    def __init__(self, data_folder, annotation_file, transform=None, args=None, print_flag=True, n_cls=4):
        """
        推理专用数据集类 - 支持crackle/wheeze标签组合
        
        Args:
            data_folder: 音频数据文件夹路径
            annotation_file: 标注文件路径（CSV或TXT格式）
            transform: 可选的变换（推理时通常不需要）
            args: 参数对象
            print_flag: 是否打印处理信息
            n_cls: 分类类别数（2或4）
        """
        self.data_folder = data_folder
        self.transform = transform
        self.args = args
        self.print_flag = print_flag
        self.n_cls = n_cls
        
        # 根据类别数设置类别列表
        if n_cls == 4:
            self.cls_list = ['normal', 'crackle', 'wheeze', 'both']
        else:  # n_cls == 2
            self.cls_list = ['normal', 'abnormal']
        
        # 音频处理参数
        self.sample_rate = 16000
        self.desired_length = 8  # 8秒
        self.n_mels = 128
        self.nfft = 1024
        self.hop = self.nfft // 2
        self.f_min = 50
        self.f_max = 2000
        self.raw_augment = 0
        
        # 读取标注文件
        self.annotation_dict = self.load_annotations(annotation_file)
        
        # 获取音频文件列表
        self.filenames = self.get_audio_filenames(data_folder)
        
        if self.print_flag:
            print('*' * 20)
            print('推理数据集初始化')
            print('分类类别数: {}'.format(n_cls))
            print('文件数量: {}'.format(len(self.filenames)))
            print('标注数量: {}'.format(len(self.annotation_dict)))
        
        # 提取呼吸周期
        self.cycle_list = []
        self.filename_to_label = {}
        self.classwise_cycle_list = [[] for _ in range(n_cls)]
        
        if self.print_flag:
            print('*' * 20)  
            print("提取呼吸周期..")
        
        # 处理每个文件
        for filename in self.filenames:
            self.filename_to_label[filename] = []
            
            # 获取该文件的标注信息
            if filename in self.annotation_dict:
                annotations = self.annotation_dict[filename]
            else:
                if self.print_flag:
                    print(f"警告: 文件 {filename} 没有找到标注信息，跳过")
                continue
                
            # 提取呼吸周期
            sample_data = self.get_individual_cycles(annotations, data_folder, filename)
            cycles_with_labels = [(data[0], data[1]) for data in sample_data]
            self.cycle_list.extend(cycles_with_labels)
            
            for d in cycles_with_labels:
                self.filename_to_label[filename].append(d[1])
                if d[1] < n_cls:  # 确保标签在有效范围内
                    self.classwise_cycle_list[d[1]].append(d)
        
        # 组织音频数据
        self.audio_data = []
        self.labels = []
        
        for sample in self.cycle_list:
            self.audio_data.append(sample)
            self.labels.append(sample[1])
        
        # 统计信息
        self.class_nums = np.zeros(n_cls)
        for sample in self.audio_data:
            if sample[1] < n_cls:  # 确保标签在有效范围内
                self.class_nums[sample[1]] += 1
        
        self.class_ratio = self.class_nums / (sum(self.class_nums) + 1e-8) * 100
        
        if self.print_flag:
            print('[推理数据集信息]')
            print('总音频周期数: {}'.format(len(self.audio_data)))
            for i, (n, p) in enumerate(zip(self.class_nums, self.class_ratio)):
                print('类别 {} {:<9}: {:<4} ({:.1f}%)'.format(i, '('+self.cls_list[i]+')', int(n), p))    
        
        # 生成频谱图（推理时不需要数据增强）
        self.audio_images = []
        for index in range(len(self.audio_data)):
            audio, label = self.audio_data[index][0], self.audio_data[index][1]
            
        #     # 生成梅尔频谱图
        #     image = self.generate_fbank(audio, self.sample_rate, n_mels=self.n_mels)
        #     self.audio_images.append((image, label))
        
        # if len(self.audio_images) > 0:
        #     self.h, self.w, _ = self.audio_images[0][0][0].shape
        # else:
        #     self.h, self.w = 0, 0
            
        # if self.print_flag:
        #     print('频谱图尺寸: {}x{}'.format(self.h, self.w))
            audio_image = []
            for aug_idx in range(self.raw_augment+1): 
                if aug_idx > 0:
                    if True:
                        audio = augment_raw_audio(audio, self.sample_rate, self.args)
                        audio = cut_pad_sample_torchaudio(torch.tensor(audio), args)
                    else:
                        audio_image.append(None)
                        continue
                
                image = generate_fbank(audio, self.sample_rate, n_mels=self.n_mels)
                audio_image.append(image)
            self.audio_images.append((audio_image, label))

        self.h, self.w, _ = self.audio_images[0][0][0].shape
        print('频谱图尺寸: {}x{}'.format(self.h, self.w))
    
    def _get_lungsound_label(self, crackle, wheeze, n_cls):
        """根据crackle和wheeze标签组合生成肺部声音标签"""
        if n_cls == 4:
            if crackle == 0 and wheeze == 0:
                return 0
            elif crackle == 1 and wheeze == 0:
                return 1
            elif crackle == 0 and wheeze == 1:
                return 2
            elif crackle == 1 and wheeze == 1:
                return 3
        
        elif n_cls == 2:
            if crackle == 0 and wheeze == 0:
                return 0
            else:
                return 1
        
        # 默认返回normal
        return 0
    
        # 定义根据crackle和wheeze值生成标签的函数
    
    def load_annotations(self, annotation_file):
        """加载标注文件"""
        annotation_dict = {}
        
        if annotation_file.endswith('.csv'):
            # CSV格式标注文件
            df = pd.read_csv(annotation_file)
            for _, row in df.iterrows():
                # 假设CSV格式为: filename, start_time, end_time, crackle, wheeze
                filename_ext = row['filename']  # 根据实际列名调整
                filename = os.path.splitext(filename_ext)[0]
                start_time = float(row['onset'])
                end_time = float(row['offset'])
                
                # 获取crackle和wheeze标签
                crackle = int(row['crackle']) if 'crackle' in row else 0
                wheeze = int(row['wheeze']) if 'wheeze' in row else 0
                
                # 使用_get_lungsound_label生成最终标签
                label = self._get_lungsound_label(crackle, wheeze, self.n_cls)
                
                if filename not in annotation_dict:
                    annotation_dict[filename] = []
                
                annotation_dict[filename].append((start_time, end_time, label))
        
        elif annotation_file.endswith('.txt'):
            # TXT格式标注文件
            with open(annotation_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:  # 需要至少5个部分: filename, start, end, crackle, wheeze
                        filename = parts[0]
                        start_time = float(parts[1])
                        end_time = float(parts[2])
                        
                        # 获取crackle和wheeze标签
                        crackle = int(parts[3])
                        wheeze = int(parts[4])
                        
                        # 使用_get_lungsound_label生成最终标签
                        label = self._get_lungsound_label(crackle, wheeze, self.n_cls)
                        
                        if filename not in annotation_dict:
                            annotation_dict[filename] = []
                        
                        annotation_dict[filename].append((start_time, end_time, label))
        
        return annotation_dict
    
    def get_audio_filenames(self, data_folder):
        """获取音频文件名列表"""
        filenames = []
        for f in os.listdir(data_folder):
            if f.endswith('.wav') or f.endswith('.mp3') or f.endswith('.flac'):
                # 去除扩展名
                filename = os.path.splitext(f)[0]
                filenames.append(filename)
        
        return sorted(filenames)
    
    def get_individual_cycles(self, annotations, data_folder, filename):
        """提取单个呼吸周期"""
        cycles = []
        
        # 查找音频文件
        audio_path = None
        for ext in ['.wav', '.mp3', '.flac']:
            potential_path = os.path.join(data_folder, filename + ext)
            if os.path.exists(potential_path):
                audio_path = potential_path
                break
        
        if audio_path is None:
            if self.print_flag:
                print(f"警告: 找不到文件 {filename} 的音频文件")
            return cycles
        
        try:
            # 加载音频
            waveform, sr = torchaudio.load(audio_path)
            
            # 重采样到目标采样率
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            
            # 单声道处理
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # 处理每个标注的周期
            for start_time, end_time, label in annotations:
                start_sample = int(start_time * self.sample_rate)
                end_sample = int(end_time * self.sample_rate)
                
                # 确保索引在有效范围内
                if start_sample < 0:
                    start_sample = 0
                if end_sample > waveform.shape[1]:
                    end_sample = waveform.shape[1]
                
                if start_sample >= end_sample:
                    continue  # 无效时间段
                
                # 提取周期音频
                cycle_audio = waveform[:, start_sample:end_sample]
                
                # 标准化长度到8秒
                target_samples = self.desired_length * self.sample_rate
                current_samples = cycle_audio.shape[1]
                
                if current_samples < target_samples:
                    # 填充
                    padding = target_samples - current_samples
                    cycle_audio = torch.nn.functional.pad(cycle_audio, (0, padding))
                elif current_samples > target_samples:
                    # 截断
                    cycle_audio = cycle_audio[:, :target_samples]
                
                cycles.append((cycle_audio, label))
        
        except Exception as e:
            if self.print_flag:
                print(f"处理文件 {audio_path} 时出错: {e}")
        
        return cycles
    
    def generate_fbank(self, audio, sample_rate, n_mels=128):
        """生成梅尔频谱图"""
        # 确保音频是单声道
        if len(audio.shape) > 1 and audio.shape[0] > 1:
            audio = audio.mean(dim=0)
        
        # 转换为梅尔频谱
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=self.nfft,
            hop_length=self.hop,
            n_mels=n_mels,
            f_min=self.f_min,
            f_max=self.f_max
        )
        
        mel_spec = mel_transform(audio)
        
        # 转换为对数尺度
        mel_spec = torchaudio.transforms.AmplitudeToDB()(mel_spec)
        
        # 标准化（使用与训练时相同的参数）
        # 注意：这些参数应该与训练时使用的相同
        mel_spec = (mel_spec - (-4.2677393)) / (4.5689974 * 2)
        
        # 添加通道维度 (C, H, W)
        mel_spec = mel_spec.unsqueeze(0)
        
        return mel_spec
    
    def __len__(self):
        return len(self.audio_images)
    
    def __getitem__(self, idx):
        image, label = self.audio_images[idx]
        
        # 应用变换（如果有）
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
# def get_annotations_inference(args, data_folder):
#     if args.class_split == 'lungsound':
#         filenames = [f.strip().split('.')[0] for f in os.listdir(data_folder) if '.txt' in f]

#         annotation_dict = {}
#         for f in filenames:
#             info, ann = extract_annotation(f, data_folder)
#             annotation_dict[f] = ann

#     elif args.class_split == 'diagnosis':
#         print('error')
            
#     return annotation_dict


def get_label(crackle, wheeze):
    if crackle == 0 and wheeze == 0:
        return 0
    elif crackle == 1 and wheeze == 0:
        return 1
    elif crackle == 0 and wheeze == 1:
        return 2
    elif crackle == 1 and wheeze == 1:
        return 3
    else:
        return -1  # 无效值