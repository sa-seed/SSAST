# # # -*- coding: utf-8 -*-
# # # @Author   : jeffcheng
# # # @Time     : 2021/9/1 - 15:13
# # # @Reference: a inference script for single audio, heavily base on demo.py and traintest.py
import os
import sys
import csv
import argparse

import numpy as np
import torch
import torchaudio
from inference_dataset import InferenceDataset
from models import ASTModel

# torchaudio.set_audio_backend("soundfile")       # switch backend
# basepath = os.path.dirname(os.path.dirname(sys.path[0]))
# sys.path.append(basepath)
# from src.models import ASTModel
# from icbhi_util import get_annotations_inference

# # download pretrained model in this directory
# os.environ['TORCH_HOME'] = '/home/respiration/SYF/ssamba/src/exp/icbhi_model/models/models/best_audio_model.pth'


# def make_features(self, args, data_folder, mel_bins, target_length=1024):
#     # waveform, sr = torchaudio.load(wav_name)
#     annotation_dict = get_annotations_inference(args, data_folder)

#     self.filenames = []
#     for f in filenames:
#         idx = f.split('_')[0] if test_fold in ['0', '1', '2', '3', '4'] else f
#         if -1 >= 0:
#             if idx in patient_dict and self.file_to_device[f] == -1:
#                 self.filenames.append(f)
#         else:
#             if idx in patient_dict:
#                 self.filenames.append(f)
    
#     self.audio_data = []
#     self.labels = []

#     if print_flag:
#         print('*' * 20)  
#         print("Extracting individual breathing cycles..")


#     fbank = torchaudio.compliance.kaldi.fbank(
#         waveform, htk_compat=True, sample_frequency=sr, use_energy=False,
#         window_type='hanning', num_mel_bins=mel_bins, dither=0.0,
#         frame_shift=10)

#     n_frames = fbank.shape[0]

#     p = target_length - n_frames
#     if p > 0:
#         m = torch.nn.ZeroPad2d((0, 0, 0, p))
#         fbank = m(fbank)
#     elif p < 0:
#         fbank = fbank[0:target_length, :]

#     fbank = (fbank - (-4.2677393)) / (4.5689974 * 2)
#     return fbank


# def load_label(label_csv):
#     with open(label_csv, 'r') as f:
#         reader = csv.reader(f, delimiter=',')
#         lines = list(reader)
#     labels = []
#     ids = []  # Each label has a unique id such as "/m/068hy"
#     for i1 in range(1, len(lines)):
#         id = lines[i1][1]
#         label = lines[i1][2]
#         ids.append(id)
#         labels.append(label)
#     return labels


# if __name__ == '__main__':

#     parser = argparse.ArgumentParser(description='Example of parser:'
#                                                  'python inference --audio_path ./0OxlgIitVig.wav '
#                                                  '--model_path ./pretrained_models/audioset_10_10_0.4593.pth')

#     parser.add_argument("--model_path", type=str, required=True,
#                         help="the trained model you want to test")
#     parser.add_argument('--audio_path',
#                         help='the audio you want to predict, sample rate 16k.',
#                         type=str, required=True)
#     parser.add_argument('--class_split', type=str, default='lungsound')

#     args = parser.parse_args()

#     label_csv = './data/class_labels_indices.csv'       # label and indices for audioset data

#     # 1. make feature for predict
#     audio_path = args.audio_path
#     feats = make_features(args, audio_path, mel_bins=128)           # shape(1024, 128)

#     # assume each input spectrogram has 100 time frames
#     input_tdim = feats.shape[0]

#     # 2. load the best model and the weights
#     checkpoint_path = args.model_path
#     ast_mdl = ASTModel(label_dim=4, input_tdim=input_tdim, imagenet_pretrain=False, audioset_pretrain=False)
#     print(f'[*INFO] load checkpoint: {checkpoint_path}')
#     checkpoint = torch.load(checkpoint_path, map_location='cuda')
#     audio_model = torch.nn.DataParallel(ast_mdl, device_ids=[0])
#     audio_model.load_state_dict(checkpoint)

#     audio_model = audio_model.to(torch.device("cuda:0"))

#     # 3. feed the data feature to model
#     feats_data = feats.expand(1, input_tdim, 128)           # reshape the feature

#     audio_model.eval()                                      # set the eval model
#     with torch.no_grad():
#         output = audio_model.forward(feats_data)
#         output = torch.sigmoid(output)
#     result_output = output.data.cpu().numpy()[0]

#     # 4. map the post-prob to label
#     labels = load_label(label_csv)

#     sorted_indexes = np.argsort(result_output)[::-1]

#     # Print audio tagging top probabilities
#     print('[*INFO] predice results:')
#     for k in range(10):
#         print('{}: {:.4f}'.format(np.array(labels)[sorted_indexes[k]],
#                                   result_output[sorted_indexes[k]]))


def create_inference_loader(data_folder, annotation_file, args, n_cls=4, batch_size=16, num_workers=4):
    """创建推理专用的数据加载器"""
    
    # 创建数据集
    dataset = InferenceDataset(
        data_folder=data_folder,
        annotation_file=annotation_file,
        args=args,
        print_flag=True,
        n_cls=n_cls  # 添加n_cls参数
    )
    
    # 创建数据加载器
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # 推理时不打乱
        num_workers=num_workers,
        pin_memory=True
    )
    
    return data_loader, dataset

def run_inference(model, data_loader, device, n_cls=4):
    """运行推理并返回结果"""
    if n_cls == 4:
        class_names = ['normal', 'crackle', 'wheeze', 'both']
    else:
        class_names = ['normal', 'abnormal']
    
    model.eval()
    all_predictions = []
    all_confidences = []
    all_labels = []
    
    with torch.no_grad():
        for batch_idx, (data, labels) in enumerate(data_loader):
            # data = data.to(device)
            task = 'ft_cls'
            test = torch.randn(1, 1024, 128)
            # 前向传播
            outputs = model(x=test,task=task)
            
            # 获取预测结果
            probabilities = torch.softmax(outputs, dim=1)
            confidences, predictions = torch.max(probabilities, 1)
            
            # 保存结果
            all_predictions.extend(predictions.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # 打印批次结果
            if batch_idx % 10 == 0:
                print(f'已处理批次 {batch_idx}/{len(data_loader)}')
    
    # 汇总结果
    results = {
        'predictions': all_predictions,
        'confidences': all_confidences,
        'true_labels': all_labels,
        'class_names': class_names,
        'n_cls': n_cls
    }
    
    return results

def print_inference_results(results):
    """打印推理结果"""
    predictions = results['predictions']
    confidences = results['confidences']
    true_labels = results['true_labels']
    class_names = results['class_names']
    n_cls = results['n_cls']
    
    print(f"\n分类模式: {n_cls}类分类")
    
    # 计算准确率（如果有真实标签）
    if len(true_labels) > 0 and not all(l == -1 for l in true_labels):  # -1表示未知标签
        correct = sum(p == t for p, t in zip(predictions, true_labels))
        accuracy = correct / len(predictions) * 100
        print(f"推理准确率: {accuracy:.2f}% ({correct}/{len(predictions)})")
    
    # 打印每个类别的统计信息
    print("\n预测结果分布:")
    for i, class_name in enumerate(class_names):
        count = sum(1 for p in predictions if p == i)
        percentage = count / len(predictions) * 100
        print(f"  {class_name}: {count} 个样本 ({percentage:.1f}%)")
    
    # 打印详细标签分布（仅适用于4分类）
    if n_cls == 4:
        print("\n详细标签分布（基于crackle/wheeze组合）:")
        crackle_only = sum(1 for p in predictions if p == 1)
        wheeze_only = sum(1 for p in predictions if p == 2)
        both = sum(1 for p in predictions if p == 3)
        normal = sum(1 for p in predictions if p == 0)
        
        print(f"  正常 (无crackle/无wheeze): {normal}")
        print(f"  仅有crackle: {crackle_only}")
        print(f"  仅有wheeze: {wheeze_only}")
        print(f"  同时有crackle和wheeze: {both}")
    
    # 打印前几个样本的详细结果
    print("\n前10个样本的详细预测:")
    for i in range(min(10, len(predictions))):
        pred_class = class_names[predictions[i]]
        confidence = confidences[i]
        
        if i < len(true_labels) and true_labels[i] != -1:
            true_class = class_names[true_labels[i]]
            print(f"  样本 {i+1}: 预测={pred_class}, 真实={true_class}, 置信度={confidence:.4f}")
        else:
            print(f"  样本 {i+1}: 预测={pred_class}, 置信度={confidence:.4f}")

# 主函数
def main():
    # 参数设置
    class Args:
        data_folder = "/home/respiration/SYF/data/database"
        annotation_file = "/home/respiration/SYF/data/dataset.csv"
        pretrained_mdl_path = '/home/respiration/SYF/ssast/SSAST-Base-Patch-400.pth'
        pad_type = 'repeat'
        sample_rate = 16000
        batch_size = 16
        num_workers = 4
        n_class = 4  
    
    args = Args()
    
    # 设备设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建数据加载器
    data_loader, dataset = create_inference_loader(
        args.data_folder, 
        args.annotation_file, 
        args,
        n_cls=args.n_class,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    


    # # 加载模型（这里需要您自己的模型加载代码）
    # model = load_your_model(n_classes=args.n_cls)  # 替换为您的模型加载代码，注意类别数
    # model = model.to(device)

    model = ASTModel(
    label_dim=args.n_class, 
    fshape=16, 
    tshape=16, 
    fstride=16, 
    tstride=16,
    input_fdim=128, 
    input_tdim=1024, 
    pretrain_stage=False,
    load_pretrained_mdl_path=args.pretrained_mdl_path)
    
    # 运行推理
    results = run_inference(model, data_loader, device, n_cls=args.n_class)
    
    # 打印结果
    print_inference_results(results)
    
    # 可选：保存结果到文件
    # save_results_to_file(results, "inference_results.json")

if __name__ == "__main__":
    main()