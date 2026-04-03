import pandas as pd
import os
from pathlib import Path

def generate_txt_files_from_csv(csv_file_path, output_folder):
    """
    根据CSV文件生成对应的TXT文件
    
    Args:
        csv_file_path: CSV文件路径
        output_folder: 输出TXT文件的文件夹路径
    """
    
    # 创建输出文件夹（如果不存在）
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 读取CSV文件
    try:
        df = pd.read_csv(csv_file_path)
        print(f"成功读取CSV文件，共 {len(df)} 行数据")
    except Exception as e:
        print(f"读取CSV文件失败: {e}")
        return
    
    # 确保CSV文件包含必要的列
    required_columns = ['filename', 'onset', 'offset', 'label']
    for col in required_columns:
        if col not in df.columns:
            print(f"CSV文件中缺少必要列: {col}")
            return
    
    # 根据label反推crackle和wheeze
    def label_to_crackle_wheeze(label):
        if label == 0:  # N
            return 0, 0
        elif label == 1:  # C
            return 1, 0
        elif label == 2:  # W
            return 0, 1
        elif label == 3:  # B
            return 1, 1
        else:
            return 0, 0  # 默认值
    
    # 按filename分组
    grouped = df.groupby('filename')
    
    # 处理每个文件
    for filename, group in grouped:
        # 生成TXT文件名（与音频文件同名，扩展名为.txt）
        txt_filename = filename.replace('.wav', '.txt')
        txt_file_path = output_path / txt_filename
        
        # 对每组数据按onset排序
        group_sorted = group.sort_values('onset')
        
        # 生成TXT文件内容
        lines = []
        for _, row in group_sorted.iterrows():
            onset = row['onset']
            offset = row['offset']
            label = int(row['label'])
            
            # 计算crackle和wheeze
            crackle, wheeze = label_to_crackle_wheeze(label)
            
            # 格式化行（保留6位小数）
            line = f"{onset:.6f}\t{offset:.6f}\t{crackle}\t{wheeze}"
            lines.append(line)
        
        # 写入TXT文件
        try:
            with open(txt_file_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines))
            print(f"已生成TXT文件: {txt_filename} (包含 {len(lines)} 个事件)")
        except Exception as e:
            print(f"生成TXT文件失败 {txt_filename}: {e}")
    
    print(f"\nTXT文件生成完成! 共生成 {len(grouped)} 个TXT文件到 {output_folder}")

# 详细版本，包含更多统计信息
def generate_txt_files_detailed(csv_file_path, output_folder):
    """
    详细版本：生成TXT文件并显示更多统计信息
    """
    
    # 创建输出文件夹
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 读取CSV文件
    try:
        df = pd.read_csv(csv_file_path)
        print(f"成功读取CSV文件，共 {len(df)} 行数据")
    except Exception as e:
        print(f"读取CSV文件失败: {e}")
        return
    
    # 确保CSV文件包含必要的列
    required_columns = ['filename', 'onset', 'offset', 'label']
    for col in required_columns:
        if col not in df.columns:
            print(f"CSV文件中缺少必要列: {col}")
            return
    
    # 根据label反推crackle和wheeze
    def label_to_crackle_wheeze(label):
        mapping = {
            0: (0, 0),  # N
            1: (1, 0),  # C
            2: (0, 1),  # W
            3: (1, 1)   # B
        }
        return mapping.get(label, (0, 0))
    
    # 按filename分组
    grouped = df.groupby('filename')
    
    # 统计信息
    total_files = 0
    total_events = 0
    crackle_wheeze_counts = {
        (0, 0): 0,  # N
        (1, 0): 0,  # C
        (0, 1): 0,  # W
        (1, 1): 0   # B
    }
    
    # 处理每个文件
    for filename, group in grouped:
        # 生成TXT文件名
        txt_filename = filename.replace('.wav', '.txt')
        txt_file_path = output_path / txt_filename
        
        # 对数据排序
        group_sorted = group.sort_values('onset')
        
        # 生成TXT文件内容
        lines = []
        for _, row in group_sorted.iterrows():
            onset = row['onset']
            offset = row['offset']
            label = int(row['label'])
            
            # 计算crackle和wheeze
            crackle, wheeze = label_to_crackle_wheeze(label)
            
            # 更新统计信息
            crackle_wheeze_counts[(crackle, wheeze)] += 1
            total_events += 1
            
            # 格式化行
            line = f"{onset:.6f}\t{offset:.6f}\t{crackle}\t{wheeze}"
            lines.append(line)
        
        # 写入TXT文件
        try:
            with open(txt_file_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines))
            print(f"已生成: {txt_filename} ({len(lines)} 个事件)")
            total_files += 1
        except Exception as e:
            print(f"生成失败 {txt_filename}: {e}")
    
    # 输出统计信息
    print(f"\nTXT文件生成完成!")
    print(f"共生成 {total_files} 个TXT文件")
    print(f"总事件数: {total_events}")
    print("事件类型分布:")
    for (crackle, wheeze), count in crackle_wheeze_counts.items():
        if count > 0:
            percentage = (count / total_events) * 100
            label_name = {
                (0, 0): "N (正常)",
                (1, 0): "C (爆裂音)",
                (0, 1): "W (哮鸣音)",
                (1, 1): "B (两者都有)"
            }.get((crackle, wheeze), "未知")
            print(f"  {label_name}: {count} 个 ({percentage:.1f}%)")

# 使用示例
if __name__ == "__main__":
    # 替换为你的实际路径
    csv_file_path = "/home/respiration/SYF/data/inference_copy.csv"  # 你的CSV文件路径
    output_folder = "/home/respiration/SYF/data/new"  # 输出TXT文件的文件夹
    
    # 使用基本版本
    generate_txt_files_from_csv(csv_file_path, output_folder)
    
    # 或使用详细版本
    # generate_txt_files_detailed(csv_file_path, output_folder)