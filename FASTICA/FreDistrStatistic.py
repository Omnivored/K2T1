import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from collections import defaultdict
import numpy as np

# 设置中文字体为黑体
plt.rcParams["font.family"] = ["SimHei"]
# 确保负号正确显示
plt.rcParams['axes.unicode_minus'] = False

# 设置文件夹路径
folder_path = r'C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate'

# 初始化全局数据存储
all_frequencies = []  # 存储所有频率值
merged_sequences = []  # 存储合并连续相同值后的序列
frequency_counts = defaultdict(int)  # 统计每个频率值的出现次数

# 遍历文件夹中的所有文件
for filename in os.listdir(folder_path):
    if filename.startswith('K2T1_validate_label_') and filename.endswith('.xlsx'):
        file_path = os.path.join(folder_path, filename)

        try:
            df = pd.read_excel(file_path)
            freq_col_name = df.columns[0]  # 'fc(Hz)'
            freq_data = df[freq_col_name].dropna().tolist()

            all_frequencies.extend(freq_data)

            # 合并连续相同值
            if freq_data:
                current_val = freq_data[0]
                current_count = 1
                for val in freq_data[1:]:
                    if val == current_val:
                        current_count += 1
                    else:
                        merged_sequences.append((current_val, current_count))
                        current_val = val
                        current_count = 1
                merged_sequences.append((current_val, current_count))

            # 更新频率计数
            for freq in freq_data:
                frequency_counts[freq] += 1

        except Exception as e:
            print(f"\n处理文件 {filename} 时出错: {str(e)}")
            continue

# 统计分析
print("\n===== 统计分析结果 =====")

if all_frequencies:
    # 基本统计量
    print("\n基本统计量:")
    print(f"总数据点数: {len(all_frequencies)}")
    print(f"合并连续相同值后的序列数: {len(merged_sequences)}")
    print(f"不同频率值的数量: {len(frequency_counts)}")
    print(f"频率范围: {min(all_frequencies):.2f} Hz - {max(all_frequencies):.2f} Hz")


    # 最常见的频率值
    print("\n最常见的10个频率值:")
    sorted_frequencies = sorted(frequency_counts.items(), key=lambda x: x[1], reverse=True)
    for freq, count in sorted_frequencies[:10]:
        print(f"频率: {freq:.2f} Hz, 出现次数: {count}")

    # 绘制频率分布图（仅线性刻度）
    plt.figure(figsize=(12, 8))

    # 线性刻度直方图
    plt.subplot(2, 1, 1)
    plt.hist(all_frequencies, bins=50, alpha=0.7, color='blue')
    plt.title('频率分布直方图', fontsize=12)
    plt.xlabel('频率 (Hz)', fontsize=10)
    plt.ylabel('频次', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)

    # 频率值vs出现次数散点图
    plt.subplot(2, 1, 2)
    x_values = [freq for freq, _ in sorted_frequencies]
    y_values = [count for _, count in sorted_frequencies]
    plt.scatter(x_values, y_values, alpha=0.5, color='red')
    plt.title('频率值 vs 出现次数', fontsize=12)
    plt.xlabel('频率 (Hz)', fontsize=10)
    plt.ylabel('出现次数', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig('frequency_distribution_linear.png', dpi=300)
    plt.show()

    # 保存统计结果到CSV
    stats_df = pd.DataFrame({
        '频率(Hz)': [freq for freq, _ in sorted_frequencies],
        '出现次数': [count for _, count in sorted_frequencies]
    })
    stats_df.to_csv('frequency_statistics.csv', index=False)

    print("\n统计结果已保存到 'frequency_statistics.csv'")
    print("频率分布图已保存到 'frequency_distribution_linear.png'")
else:
    print("没有找到有效的频率数据")