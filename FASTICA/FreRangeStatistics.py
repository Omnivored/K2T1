import os
import pandas as pd

# 设置文件夹路径
folder_path = r'C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate'

# 初始化全局统计数据
global_max_freq = float('-inf')
global_max_bandwidth = 0
global_min_freq = float('inf')
global_min_bandwidth = 0
global_max_file = ''
global_min_file = ''

# 遍历文件夹中的所有文件
for filename in os.listdir(folder_path):
    # 检查文件是否为xlsx文件且符合命名模式
    if filename.startswith('K2T1_validate_label_') and filename.endswith('.xlsx'):
        file_path = os.path.join(folder_path, filename)

        try:
            # 读取Excel文件
            df = pd.read_excel(file_path)

            # 获取第一列和第二列的名称（假设第一行为列名）
            freq_col_name = df.columns[0]  # 'fc(Hz)'
            bw_col_name = df.columns[1]  # 'bw(Hz)'

            # 跳过空数据框
            if df.empty:
                print(f"文件 {filename} 为空，跳过。")
                continue

            # 找到频率列的最大值和最小值及其对应的带宽
            max_freq_row = df.loc[df[freq_col_name].idxmax()]
            min_freq_row = df.loc[df[freq_col_name].idxmin()]

            # 输出当前文件的统计信息
            print(f"\n文件: {filename}")
            print(f"最大值: {max_freq_row[freq_col_name]:.2f} Hz, 对应的带宽: {max_freq_row[bw_col_name]:.2f} Hz")
            print(f"最小值: {min_freq_row[freq_col_name]:.2f} Hz, 对应的带宽: {min_freq_row[bw_col_name]:.2f} Hz")

            # 更新全局统计数据
            if max_freq_row[freq_col_name] > global_max_freq:
                global_max_freq = max_freq_row[freq_col_name]
                global_max_bandwidth = max_freq_row[bw_col_name]
                global_max_file = filename

            if min_freq_row[freq_col_name] < global_min_freq:
                global_min_freq = min_freq_row[freq_col_name]
                global_min_bandwidth = min_freq_row[bw_col_name]
                global_min_file = filename

        except Exception as e:
            print(f"\n处理文件 {filename} 时出错: {str(e)}")
            continue

# 输出全局统计结果
print("\n===== 全局统计结果 =====")
print(
    f"所有文件中的最大值: {global_max_freq:.2f} Hz, 对应的带宽: {global_max_bandwidth:.2f} Hz, 文件: {global_max_file}")
print(
    f"所有文件中的最小值: {global_min_freq:.2f} Hz, 对应的带宽: {global_min_bandwidth:.2f} Hz, 文件: {global_min_file}")