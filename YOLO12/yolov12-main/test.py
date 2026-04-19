import os
import pandas as pd

# 定义调制类型到分类编号的映射
modtype_to_id = {
    # 幅度调制（AM）
    'AM-DSB-SC': 0,
    'AM-SSB-SC': 1,
    'AM-DSB-WC': 2,
    'AM-SSB-WC': 3,

    # 频率调制（FM）
    'FM': 4,

    # 振幅键控（ASK）
    '2ASK': 5,
    '4ASK': 6,

    # 相移键控（PSK）
    'BPSK': 7,
    'QPSK': 8,
    'pi/4DQPSK': 9,
    '8PSK': 10,
    '16PSK': 11,
    'OQPSK': 12,

    # 正交幅度调制（QAM）
    '16QAM': 13,
    '32QAM': 14,
    '64QAM': 15,
    '128QAM': 16,
    '256QAM': 17,

    # 振幅相移键控（APSK）
    '16APSK': 18,
    '32APSK': 19,
    '64APSK': 20,
    '128APSK': 21,

    # 频移键控（FSK）
    '2FSK': 22,
    'MSK': 23,
    'GMSK': 24,
    'CPFSK': 25,

    # 正交频分复用（OFDM）
    'OFDM_16QAM': 26,
    'OFDM_64QAM': 27
}


def process_xlsx_to_txt(xlsx_dir, output_dir):
    # 遍历目录下所有xlsx文件
    for filename in os.listdir(xlsx_dir):
        if filename.endswith('.xlsx'):
            xlsx_path = os.path.join(xlsx_dir, filename)
            txt_path = os.path.join(output_dir, filename.replace('.xlsx', '.txt'))

            # 读取xlsx文件，跳过第一行  表头
            df = pd.read_excel(xlsx_path, header=None, skiprows=1)

            with open(txt_path, 'w') as f:
                for _, row in df.iterrows():
                    # 按位置索引获取数据
                    # 顺序: fc(Hz), bw(Hz), start(s), end(s), modtype
                    center_x = ((row[2] + row[3]) / 2) * 10  # (start + end)/2
                    center_y = (row[0]) / 10000000  # fc(Hz)
                    width = (row[3] - row[2]) * 10  # end - start
                    height = row[1] / 10000000  # bw(Hz)
                    modtype = str(row[4])  # modtype

                    # 获取分类编号
                    class_id = modtype_to_id.get(modtype, -1)

                    # 写入txt文件
                    line = f"{class_id} {center_x} {center_y} {width} {height}\n"
                    f.write(line)


xlsx_dir = "C:/Users/omni/Desktop/先锋杯/解压缩文件/K2T1_validate"
output_dir = "E:/YOLO12/yolo_label"
os.makedirs(output_dir, exist_ok=True)
process_xlsx_to_txt(xlsx_dir, output_dir)