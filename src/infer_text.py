import pandas as pd
import os

def filter_and_save_matching_events_robust(txt_file_path, output_csv_path):
    """
    更健壮的版本：处理可能的格式问题
    """
    
    # 读取txt文件的所有行
    try:
        with open(txt_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 跳过前两行（标题和分隔线）
        data_lines = lines[2:]
        
        # 解析每一行
        data = []
        for line in data_lines:
            line = line.strip()
            if not line:
                continue
                
            parts = line.split('\t')
            if len(parts) >= 7:  # 确保有足够的列
                data.append(parts)
        
        # 创建DataFrame
        df = pd.DataFrame(data, columns=['文件名', '事件ID', '起始时间', '结束时间', '预测类别', '概率', '置信度'])
        
        print(f"成功读取 {len(df)} 行数据")
    except Exception as e:
        print(f"读取txt文件失败: {e}")
        return
    
    # 过滤事件ID与预测类别相同的行
    try:
        # 转换为数值类型
        df['事件ID'] = pd.to_numeric(df['事件ID'], errors='coerce')
        df['预测类别'] = pd.to_numeric(df['预测类别'], errors='coerce')
        df['起始时间'] = pd.to_numeric(df['起始时间'], errors='coerce')
        df['结束时间'] = pd.to_numeric(df['结束时间'], errors='coerce')
        
        # 删除包含NaN值的行
        df_clean = df.dropna(subset=['事件ID', '预测类别', '起始时间', '结束时间'])
        
        # 过滤匹配的事件
        matching_events = df_clean[df_clean['事件ID'] == df_clean['预测类别']]
        
        print(f"找到 {len(matching_events)} 个事件ID与预测类别相同的事件")
        
        if len(matching_events) == 0:
            print("没有找到匹配的事件，不创建输出文件")
            return
        
        # 创建输出DataFrame
        output_data = []
        
        for idx, (_, row) in enumerate(matching_events.iterrows()):
            # 创建新行，按照要求的格式
            new_row = {
                'Unnamed': idx,
                'filename': row['文件名'],
                'onset': row['起始时间'],
                'offset': row['结束时间'],
                'label': int(row['预测类别'])  # 确保是整数
            }
            output_data.append(new_row)
        
        # 创建DataFrame
        output_df = pd.DataFrame(output_data)
        
        # 保存为CSV文件
        output_df.to_csv(output_csv_path, index=False)
        print(f"成功保存 {len(output_df)} 个事件到 {output_csv_path}")
        
        # 显示统计信息
        print("\n统计信息:")
        print(f"总事件数: {len(df)}")
        print(f"有效事件数: {len(df_clean)}")
        print(f"匹配事件数: {len(matching_events)}")
        
        # 显示前几行作为示例
        print("\n输出文件前5行示例:")
        print(output_df.head())
        
    except Exception as e:
        print(f"处理数据时出错: {e}")

# 使用示例
if __name__ == "__main__":
    # 替换为你的文件路径
    txt_file_path = "/home/respiration/SYF/data/inference_results_3.txt"  # 替换为你的txt文件路径
    output_csv_path = "/home/respiration/SYF/data/inference.csv"  # 替换为输出CSV文件路径
    
    filter_and_save_matching_events_robust(txt_file_path, output_csv_path)