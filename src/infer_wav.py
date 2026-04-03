import pandas as pd
import shutil
from pathlib import Path

def simple_copy_files(csv_file_path, source_folder, target_folder):
    """
    简化版本：假设文件名格式规范，直接基于CSV中的文件名复制文件
    
    Args:
        csv_file_path: 包含filename列的CSV文件路径
        source_folder: 源文件所在文件夹
        target_folder: 目标文件夹路径
    """
    
    # 创建目标文件夹
    target_path = Path(target_folder)
    target_path.mkdir(parents=True, exist_ok=True)
    
    # 读取CSV文件
    df = pd.read_csv(csv_file_path)
    
    # 获取文件名列（假设列名为'filename'）
    filenames = df['filename'].str.replace('.wav', '', regex=False).unique()
    
    # 复制文件
    copied_files = []
    missing_files = []
    
    for filename in filenames:
        filename = str(filename).strip()
        
        # 尝试复制.wav文件
        wav_file = Path(source_folder) / f"{filename}.wav"
        if wav_file.exists():
            shutil.copy2(wav_file, target_path / wav_file.name)
            copied_files.append(wav_file.name)
        else:
            missing_files.append(wav_file.name)
        
        # 尝试复制.txt文件
        txt_file = Path(source_folder) / f"{filename}.txt"
        if txt_file.exists():
            shutil.copy2(txt_file, target_path / txt_file.name)
            copied_files.append(txt_file.name)
        else:
            missing_files.append(txt_file.name)
    
    # 输出结果
    print(f"成功复制 {len(copied_files)} 个文件")
    print(f"缺失 {len(missing_files)} 个文件")
    
    if missing_files:
        print("缺失的文件:")
        for file in missing_files:
            print(f"  {file}")

# 使用示例
if __name__ == "__main__":
    csv_file_path = "/home/respiration/SYF/data/inference_copy.csv"
    source_folder = "/home/respiration/SYF/data/database"
    target_folder = "/home/respiration/SYF/data/new"
    
    simple_copy_files(csv_file_path, source_folder, target_folder)