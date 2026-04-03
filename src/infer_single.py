import torch
import torchaudio
import numpy as np
from torch import nn
from models import ASTModel
import os
import torch
import torchaudio
from pathlib import Path
import pandas as pd
from inference_dataset import get_label
# def batch_audio_inference(folder_path, output_file, model, sample_rate=16000, target_length=1024):
#     """
#     批量处理文件夹中的音频文件进行推理
    
#     Args:
#         folder_path: 音频文件夹路径
#         output_file: 输出结果文件路径
#         model: 加载的AST模型
#         sample_rate: 音频采样率
#         target_length: 时间维度长度
#     """
    
#     # 确保模型在评估模式
#     model.eval()
    
#     # 获取所有wav文件
#     audio_files = list(Path(folder_path).glob("*.wav"))
#     print(f"找到 {len(audio_files)} 个wav文件")
    
#     # 创建预处理转换
#     mel_transform = torchaudio.transforms.MelSpectrogram(
#         sample_rate=sample_rate,
#         n_mels=128,
#         n_fft=2048,
#         hop_length=512
#     )
    
#     # 打开输出文件
#     with open(output_file, 'w', encoding='utf-8') as f:
#         # 写入文件头
#         f.write("文件名\t预测类别\t概率\t置信度\n")
#         f.write("-" * 50 + "\n")
        
#         # 处理每个音频文件
#         for i, audio_path in enumerate(audio_files):
#             try:
#                 print(f"处理文件 {i+1}/{len(audio_files)}: {audio_path.name}")
                
#                 # 1. 加载音频
#                 waveform, sr = torchaudio.load(audio_path)
                
#                 # 2. 重采样
#                 if sr != sample_rate:
#                     resampler = torchaudio.transforms.Resample(sr, sample_rate)
#                     waveform = resampler(waveform)
                
#                 # 3. 转换为单声道
#                 if waveform.shape[0] > 1:
#                     waveform = waveform.mean(dim=0, keepdim=True)
                
#                 # 4. 提取mel频谱图
#                 mel_spec = mel_transform(waveform)
#                 log_mel_spec = torch.log(mel_spec + 1e-6)
                
#                 # 5. 调整时间维度
#                 if log_mel_spec.shape[2] > target_length:
#                     log_mel_spec = log_mel_spec[:, :, :target_length]
#                 else:
#                     pad_length = target_length - log_mel_spec.shape[2]
#                     log_mel_spec = torch.nn.functional.pad(
#                         log_mel_spec, (0, pad_length), mode='constant', value=0
#                     )
                
#                 # 6. 添加batch维度并推理
#                 input_tensor = log_mel_spec.unsqueeze(0)
                
#                 with torch.no_grad():
#                     outputs = model(x=input_tensor, task="ft_avgtok")
#                     probabilities = torch.softmax(outputs, dim=1)
                
#                 # 7. 获取预测结果
#                 top_prob, top_class = torch.max(probabilities, dim=1)
#                 confidence = "高" if top_prob.item() > 0.7 else "中" if top_prob.item() > 0.5 else "低"
                
#                 # 8. 写入结果
#                 result_line = f"{audio_path.name}\t{top_class.item()}\t{top_prob.item():.4f}\t{confidence}\n"
#                 f.write(result_line)
#                 f.flush()  # 实时写入
                
#                 print(f"  预测结果: 类别{top_class.item()}, 概率{top_prob.item():.4f}, 置信度{confidence}")
                
#             except Exception as e:
#                 error_msg = f"{audio_path.name}\tERROR\t-\t{str(e)}\n"
#                 f.write(error_msg)
#                 print(f"  处理失败: {e}")
#                 continue
    
#     print(f"\n推理完成!结果已保存到: {output_file}")

def batch_audio_inference(folder_path, csv_path, output_file, model, sample_rate=16000, target_duration=8, target_length=1024):
    """
    批量处理音频事件进行推理,根据CSV中的Onset和Offset,分割音频事件填充至目标时长
    
    Args:
        folder_path: 音频文件夹路径
        csv_path: 包含Onset和Offset信息的CSV文件路径
        output_file: 输出结果文件路径
        model: 加载的AST模型
        sample_rate: 音频采样率
        target_duration: 目标音频时长（秒）
        target_length: 时间维度长度
    """
    
    # 确保模型在评估模式
    model.eval()
    
    # 读取CSV文件
    try:
        df = pd.read_csv(csv_path)
        print(f"读取到 {len(df)} 个音频事件")
        
        # 按照数据集顺序排序（假设CSV中已经按音频顺序排列）
        # 如果没有特定顺序，可以按文件名排序
        if 'Unnamed' in df.columns:
            df = df.sort_values(by='Unnamed')
        print("已按数据集顺序排序事件")
    except Exception as e:
        print(f"读取CSV文件失败: {e}")
        return
    
    # 获取所有wav文件
    audio_files = list(Path(folder_path).glob("*.wav"))
    print(f"找到 {len(audio_files)} 个wav文件")
    
    # 创建预处理转换
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_mels=128,
        n_fft=2048,
        hop_length=512
    )
    
    # 打开输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        # 写入文件头
        f.write("文件名\t事件ID\t起始时间\t结束时间\t预测类别\t概率\t置信度\n")
        f.write("-" * 80 + "\n")
        
        processed_events_count = 0
        
        # 处理每个音频文件
        for audio_path in audio_files:
            try:
                print(f"处理文件: {audio_path.name}")
                
                # 加载音频文件
                waveform, orig_sr = torchaudio.load(audio_path)
                
                # 重采样
                if orig_sr != sample_rate:
                    resampler = torchaudio.transforms.Resample(orig_sr, sample_rate)
                    waveform = resampler(waveform)
                
                # 转换为单声道
                if waveform.shape[0] > 1:
                    waveform = waveform.mean(dim=0, keepdim=True)
                
                # 获取当前文件的事件
                file_events = df[df['filename'] == audio_path.name]
                if len(file_events) == 0:
                    print(f"  警告: 未找到文件 {audio_path.name} 的事件信息")
                    continue
                
                # 处理每个事件
                for _, event in file_events.iterrows():
                    try:
                        onset = event['onset']  # 开始时间（秒）
                        offset = event['offset']  # 结束时间（秒）
                        # event_id = event.get('EventID', f"onset{onset:.2f}")
                        crackle = event['crackle']
                        wheeze = event['wheeze']
                        true_label = get_label(crackle, wheeze)
                        
                        # 计算样本索引
                        onset_sample = int(onset * sample_rate)
                        offset_sample = int(offset * sample_rate)
                        
                        # 确保索引不超出范围
                        onset_sample = max(0, min(onset_sample, waveform.shape[1] - 1))
                        offset_sample = max(onset_sample + 1, min(offset_sample, waveform.shape[1]))
                        
                        # 提取事件片段
                        event_waveform = waveform[:, onset_sample:offset_sample]
                        
                        # 计算目标样本长度
                        target_samples = int(target_duration * sample_rate)
                        current_length = event_waveform.shape[1]
                        
                        # 填充或截断至目标长度
                        if current_length < target_samples:
                            # 需要填充
                            padding_size = target_samples - current_length
                            event_waveform = torch.nn.functional.pad(
                                event_waveform, 
                                (0, padding_size), 
                                mode='constant', 
                                value=0
                            )
                        elif current_length > target_samples:
                            # 需要截断
                            event_waveform = event_waveform[:, :target_samples]
                        
                        # 转换为Mel频谱图
                        mel_spec = mel_transform(event_waveform)
                        log_mel_spec = torch.log(mel_spec + 1e-6)
                        
                        # 调整时间维度到target_length
                        if log_mel_spec.shape[2] > target_length:
                            log_mel_spec = log_mel_spec[:, :, :target_length]
                        else:
                            pad_length = target_length - log_mel_spec.shape[2]
                            log_mel_spec = torch.nn.functional.pad(
                                log_mel_spec, (0, pad_length), mode='constant', value=0
                            )
                        
                        # 添加batch维度并推理
                        input_tensor = log_mel_spec.unsqueeze(0)
                        
                        with torch.no_grad():
                            outputs = model(x=input_tensor, task="ft_cls")
                            probabilities = torch.softmax(outputs, dim=1)
                        
                        # 获取预测结果
                        top_prob, top_class = torch.max(probabilities, dim=1)
                        confidence = "高" if top_prob.item() > 0.7 else "中" if top_prob.item() > 0.5 else "低"
                        
                        # 写入结果
                        result_line = f"{audio_path.name}\t{true_label}\t{onset:.2f}\t{offset:.2f}\t{top_class.item()}\t{top_prob.item():.4f}\t{confidence}\n"
                        f.write(result_line)
                        f.flush()  # 实时写入
                        
                        processed_events_count += 1
                        print(f"  事件 {onset:.2f}-{offset:.2f}s -> 类别{top_class.item()}, 概率{top_prob.item():.4f}, 置信度{confidence}")
                        
                    except Exception as e:
                        error_msg = f"{audio_path.name}\t{true_label}\t{onset:.2f}\t{offset:.2f}\tERROR\t-\t{str(e)}\n"
                        f.write(error_msg)
                        print(f"  处理事件 {onset:.2f}-{offset:.2f}s 失败: {e}")
                        continue
                        
            except Exception as e:
                error_msg = f"{audio_path.name}\t-\t-\t-\tERROR\t-\t{str(e)}\n"
                f.write(error_msg)
                print(f"处理文件 {audio_path.name} 时出错: {e}")
                continue
    
    print(f"\n推理完成! 共处理 {processed_events_count} 个音频事件，结果已保存到: {output_file}")

def batch_inference_with_existing_pipeline(folder_path, output_file, pipeline):
    """
    使用已有的推理管道进行批量处理
    """
    # 获取所有wav文件
    audio_files = list(Path(folder_path).glob("*.wav"))
    print(f"找到 {len(audio_files)} 个wav文件")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # 写入文件头
        f.write("文件名\t预测类别\t概率\t置信度\n")
        f.write("-" * 50 + "\n")
        
        for i, audio_path in enumerate(audio_files):
            try:
                print(f"处理文件 {i+1}/{len(audio_files)}: {audio_path.name}")
                
                # 使用pipeline进行推理
                probabilities = pipeline.predict(str(audio_path))
                top_predictions = pipeline.get_top_predictions(probabilities, top_k=1)
                
                prob = top_predictions['probabilities'][0]
                class_idx = top_predictions['class_indices'][0]
                confidence = "高" if prob > 0.7 else "中" if prob > 0.5 else "低"
                
                # 写入结果
                result_line = f"{audio_path.name}\t{class_idx}\t{prob:.4f}\t{confidence}\n"
                f.write(result_line)
                f.flush()
                
                print(f"  预测结果: 类别{class_idx}, 概率{prob:.4f}, 置信度{confidence}")
                
            except Exception as e:
                error_msg = f"{audio_path.name}\tERROR\t-\t{str(e)}\n"
                f.write(error_msg)
                print(f"  处理失败: {e}")
                continue
    
    print(f"\n推理完成!结果已保存到: {output_file}")

# 使用示例
if __name__ == "__main__":
    # 初始化模型
    model = ASTModel(
        label_dim=4,  # 根据您的实际类别数调整
        fshape=16, 
        tshape=16, 
        fstride=16, 
        tstride=16,
        input_fdim=128, 
        input_tdim=1024, 
        pretrain_stage=False,
        load_pretrained_mdl_path="/home/respiration/SYF/ssast/src/exp/icbhi_model/best_audio_model.pth"
    )
    
    # 音频文件夹路径
    audio_folder = "/home/respiration/SYF/data/database/"
    # 输出文件路径
    output_txt = "/home/respiration/SYF/data/inference_results_3.txt"
    csv_path = "/home/respiration/SYF/data/dataset.csv" 
    
    # 方法1: 直接使用模型进行批量推理
    batch_audio_inference(audio_folder, csv_path, output_txt, model)
    
    # 或者方法2: 使用已有的pipeline（如果您已经创建了AudioInferencePipeline实例）
    # pipeline = AudioInferencePipeline(model)
    # batch_inference_with_existing_pipeline(audio_folder, output_txt, pipeline)