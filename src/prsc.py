import os
import glob

def integrate_files_simple(folder_path, target_id, output_dir=None):
    """简化版本:直接整合指定ID的文件"""
    
    # 查找所有匹配的文件
    pattern = os.path.join(folder_path, f"{target_id}_*.txt")
    files = glob.glob(pattern)
    
    if not files:
        print(f"未找到ID为 {target_id} 的文件")
        return
    
    # 整合内容
    all_lines = []
    for file_path in files:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            all_lines.extend(lines)

    # 设置输出路径
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)  # 确保目录存在
        output_file = os.path.join(output_dir, f"integrated_{target_id}.txt")
    else:
        output_file = f"integrated_{target_id}.txt"
    
    # 保存结果
    output_file = f"integrated_{target_id}.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(all_lines)
    
    print(f"成功整合 {len(files)} 个文件到 {output_file}")

# 使用示例
folder_path = "/home/respiration/SYF/m2d-master/m2d-master/app/icbhi_sprs/data/icbhi_dataset/audio_test_data/ICBHI_final_database"  # 替换为你的文件夹路径
target_id = "226"  # 替换为你要整合的ID
output_directory = '/home/respiration/SYF/ssast/src'
integrate_files_simple(folder_path, target_id, output_directory)