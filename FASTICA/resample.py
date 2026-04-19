import numpy as np
import scipy
import os



def resample_dat(input_path, output_path):
    # 采样率10e6->10e4，起始索引0，步长down_factor=100
    original_sr = 10e6
    target_sr = 10e4
    down_factor = int(original_sr / target_sr)
    data = np.fromfile(input_path, dtype=np.int16)
    # 分离I路和Q路数据
    i_data = data[::2]
    q_data = data[1::2]
    complex_signal = i_data + 1j * q_data
    print(complex_signal[0], complex_signal[100])
    # resample_complex_signal = scipy.signal.resample_poly(complex_signal, 10e5, 10e7)
    resampled_data = complex_signal[::down_factor]

    resampled_data.tofile(output_path)
    print(resampled_data[0], resampled_data[1])



# def process_folder(input_dir, output_dir):
#     # 获取所有.dat文件
#     data_files = [f for f in os.listdir(input_dir) if f.endswith('.dat')]
#
#     if not data_files:
#         print(f'未找到.dat文件在目录: {input_dir}')
#         return
#     i = 0
#     for  filename in data_files:
#         data_file = os.path.join(input_dir, filename)
#         num_str = filename.split('_')[-1].split('.')[0]
#         i += 1
#         output_dir = f'K2T1_resample_10e4/{num_str}.dat'
#         if i >5:
#             break
#         try:
#             resample_dat(input_dir, output_dir)
#         except Exception as e:
#             print(f'处理文件失败: {data_file} - {str(e)}')










input_path = r"E:\ModulationRecognition\K2T1_validate\01001.dat"
output_path = r"E:\ModulationRecognition\K2T1_resample_10e4.dat"
input_dir = r"E:\ModulationRecognition\K2T1_validate"
resample_dat(input_path, output_path )
# process_folder(input_dir, output_path)