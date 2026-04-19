import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']


def process_signal_files(process_type, input_dir, data_file=None, output_dir=None):
    # 检查输入参数
    if process_type not in ['file', 'folder']:
        raise ValueError("无效的type")

    if output_dir is None:
        output_dir = input_dir

    os.makedirs(output_dir, exist_ok=True)

    fs = 100e6  # 默认采样率100MHz

    if process_type == 'file':
        process_single_file(input_dir, data_file, output_dir, fs)
    else:
        process_folder(input_dir, output_dir, fs)


def process_single_file(input_dir, data_file, output_dir, fs):
    # 提取文件名和编号
    filename = os.path.basename(data_file)
    num_str = filename.split('_')[-1].split('.')[0]

    # 构建标签文件名
    label_name = f'K2T1_validate_label_{num_str}.xlsx'
    label_file = os.path.join(input_dir, label_name)

    if not os.path.exists(label_file):
        print(f'未找到对应的标签文件: {label_file}')
        return

    try:
        # 读取标签数据
        label_data = pd.read_excel(label_file, header=None)

        # 检查数据有效性
        if len(label_data) < 2:
            raise ValueError('标签文件数据不足（至少需要1行数据）')
        if len(label_data.columns) < 4:
            raise ValueError('标签文件至少需要4列数据')

        # 提取数据并重命名列
        label_data = label_data.iloc[1:, :4]
        label_data.columns = ['fc', 'bw', 'start', 'end']

        # 读取波形数据并绘制语谱图
        fig = read_and_plot_complex_signal(data_file, num_str, fs)

        # 保存原始语谱图
        output_file = os.path.join(output_dir, f'{num_str}.png')
        fig.savefig(output_file)

        plt.close(fig)

        print(f'已处理并保存: {output_file}')
    except Exception as e:
        print(f'处理失败: {data_file} - {str(e)}')


def process_folder(input_dir, output_dir, fs):
    # 获取所有.dat文件
    data_files = [f for f in os.listdir(input_dir) if f.endswith('.dat')]

    if not data_files:
        print(f'未找到.dat文件在目录: {input_dir}')
        return

    for filename in data_files:
        data_file = os.path.join(input_dir, filename)
        try:
            process_single_file(input_dir, data_file, output_dir, fs)
        except Exception as e:
            print(f'处理文件失败: {data_file} - {str(e)}')


def read_and_plot_complex_signal(file_path, num_str, fs):
    # 读取二进制文件
    data = np.fromfile(file_path, dtype=np.int16)
    
    # 分离I路和Q路数据
    i_data = data[::2]
    q_data = data[1::2]
    complex_signal = i_data + 1j * q_data
    
    # 计算语谱图
    window = 4096
    overlap = window // 2
    nfft = window
    f, t, Sxx = signal.spectrogram(complex_signal, fs=fs, window='hann',
                                  nperseg=window, noverlap=overlap, nfft=nfft,
                                  return_onesided=False)
    
    # 绘制纯净语谱图
    fig = plt.figure(figsize=(10, 8))
    plt.imshow(10 * np.log10(np.abs(Sxx)), aspect='auto', extent=(f[0]/1e6, f[-1]/1e6, t[-1], t[0]))
    
    # 移除所有轴和标记
    plt.axis('off')
    plt.tight_layout(pad=0)
    
    return fig



# 使用示例
if __name__ == '__main__':
    input_dir = r'C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate'
    data_file = r'C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate\K2T1_validate_01003.dat'
    output_dir = r'C:\Users\omni\Desktop\先锋杯\解压缩文件\labels'

    # 处理单个文件
    process_signal_files('file', input_dir, data_file, output_dir)

    # 批量处理文件夹
    # process_signal_files('folder', input_dir, output_dir=output_dir)