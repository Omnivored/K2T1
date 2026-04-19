import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm
import math
import time
import psutil
import GPUtil
import threading
import traceback
import torch.nn.functional as F
# 配置参数
class Config:
    # 数据参数
    sample_rate = 100e6  # 100Msps
    duration = 0.1       # 0.1秒
    total_samples = int(sample_rate * duration)  # 10M采样点
    
    # 预处理参数
    frame_size = 5000    # 每帧50μs (5000采样点)
    frame_step = 2500    # 帧移25μs (50%重叠)
    num_frames = (total_samples - frame_size) // frame_step + 1
    
    # 模型参数
    d_model = 256        # 模型维度
    nhead = 8            # 注意力头数
    num_layers = 6       # Transformer层数
    conv_channels = 64   # 卷积通道数
    
    # 训练参数
    batch_size = 16
    learning_rate = 3e-4
    epochs = 4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_path = "signal_transformer.pth"
    log_file = "training_log.txt"

config = Config()

# ===================== 系统监控类 =====================
class SystemMonitor:
    def __init__(self, interval=5):
        """初始化系统监控器"""
        self.interval = interval
        self.running = False
        self.monitor_thread = None
        self.log_file = "system_monitor.log"
        self.stage = "Initializing"
        self.last_update = time.time()
        self.resource_info = ""
        
        # 创建日志文件并写入标题
        with open(self.log_file, "w") as f:
            f.write("Timestamp,CPU(%),RAM(GB),GPU(%),GPU_Mem(GB),Stage\n")
    
    def start(self):
        """启动监控线程"""
        if not self.running:
            self.running = True
            self.monitor_thread = threading.Thread(target=self.monitor_loop)
            self.monitor_thread.daemon = True
            self.monitor_thread.start()
            print(f"[Monitor] System monitoring started. Logging to {self.log_file}")
    
    def stop(self):
        """停止监控线程"""
        if self.running:
            self.running = False
            self.monitor_thread.join()
            print("[Monitor] System monitoring stopped.")
    
    def monitor_loop(self):
        """监控循环"""
        while self.running:
            try:
                # 获取系统资源使用情况
                cpu_percent = psutil.cpu_percent()
                ram = psutil.virtual_memory()
                ram_gb = ram.used / (1024 ** 3)
                gpu_percent = 0
                gpu_mem_gb = 0
                
                try:
                    gpus = GPUtil.getGPUs()
                    if gpus:
                        gpu = gpus[0]
                        gpu_percent = gpu.load * 100
                        gpu_mem_gb = gpu.memoryUsed / 1024
                except Exception:
                    pass
                
                # 更新资源信息字符串
                self.resource_info = (
                    f"CPU: {cpu_percent:.1f}% | "
                    f"RAM: {ram_gb:.1f}/{ram.total/(1024**3):.1f}GB | "
                    f"GPU: {gpu_percent:.1f}% | "
                    f"GPU Mem: {gpu_mem_gb:.1f}GB"
                )
                
                # 写入日志
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                with open(self.log_file, "a") as f:
                    f.write(f"{timestamp},{cpu_percent:.1f},{ram_gb:.2f},{gpu_percent:.1f},{gpu_mem_gb:.2f},{self.stage}\n")
                
                time.sleep(self.interval)
            except Exception as e:
                print(f"[Monitor Error] {str(e)}")
                time.sleep(1)
    
    def set_stage(self, stage_name):
        """设置当前执行阶段名称"""
        if stage_name != self.stage:
            self.stage = stage_name
            self.last_update = time.time()
            print(f"\n===== Entering stage: {stage_name} =====")
    
    def get_status(self):
        """获取当前监控状态"""
        return f"[{self.stage}] | {self.resource_info}"

# 创建全局监控器
monitor = SystemMonitor(interval=5)

# 1. 数据预处理
class SignalDataset(Dataset):
    def __init__(self, data_dir, label_dir, file_indices, stage_name="Dataset"):
        self.data_dir = data_dir
        self.label_dir = label_dir
        self.file_indices = file_indices
        self.file_frames = []
        self.stage_name = stage_name
        
        # 更新监控器状态
        monitor.set_stage(f"{stage_name} - Preprocessing")
        
        # 计算每个文件包含的帧信息
        print(f"Preparing {stage_name} with {len(file_indices)} files...")
        
        # 使用进度条显示处理进度
        with tqdm(total=len(file_indices), desc=f"Processing {stage_name} files") as pbar:
            for idx in file_indices:
                num_frames = config.num_frames
                self.file_frames.extend([(idx, i) for i in range(num_frames)])
                pbar.update(1)
                pbar.set_postfix_str(monitor.get_status())
        
        print(f"{stage_name} initialized with {len(self)} frames.")
    
    def __len__(self):
        return len(self.file_frames)
    
    def __getitem__(self, idx):
        file_idx, frame_idx = self.file_frames[idx]
        
        # 加载数据文件
        data_file = os.path.join(self.data_dir, f"K2T1_validate_010{file_idx:02d}.dat")
        iq_data = self.load_dat_file(data_file)
        
        # 提取当前帧数据
        start_idx = frame_idx * config.frame_step
        end_idx = start_idx + config.frame_size
        frame_data = iq_data[start_idx:end_idx]
        
        # 标准化
        frame_data = (frame_data - np.mean(frame_data)) / np.std(frame_data)
        
        # 加载标签文件
        label_file = os.path.join(self.label_dir, f"K2T1_validate_label_010{file_idx:02d}.xlsx")        
        labels = self.load_labels(label_file, start_idx/config.sample_rate, 
                                 end_idx/config.sample_rate)
        
        # 转换为张量
        frame_tensor = torch.tensor(np.stack([frame_data.real, frame_data.imag]), 
                                   dtype=torch.float32)
        label_tensor = torch.tensor(labels, dtype=torch.float32)
        
        return frame_tensor, label_tensor
    
    def load_dat_file(self, file_path):
        # 读取16bit二进制数据
        raw_data = np.fromfile(file_path, dtype=np.int16)
        
        # 转换为IQ复信号
        i_data = raw_data[::2].astype(np.float32)
        q_data = raw_data[1::2].astype(np.float32)
        iq_data = i_data + 1j * q_data
        
        return iq_data
    
    def load_labels(self, file_path, frame_start, frame_end):
        # 读取Excel标签
        df = pd.read_excel(file_path)
        
        # 初始化标签向量: [存在概率, start, end, fc, bw]
        labels = np.zeros(5, dtype=np.float32)
        
        # 查找在当前帧时间范围内的信号
        for _, row in df.iterrows():
            signal_start = row['start(s)']
            signal_end = row['end(s)']
            
            # 检查信号是否与当前帧重叠
            if signal_end > frame_start and signal_start < frame_end:
                overlap_start = max(signal_start, frame_start)
                overlap_end = min(signal_end, frame_end)
                overlap_ratio = (overlap_end - overlap_start) / (signal_end - signal_start)
                
                # 如果重叠比例足够大，则使用此信号
                if overlap_ratio > 0.3:
                    labels[0] = 1.0  # 存在信号
                    labels[1] = (overlap_start - frame_start) / (frame_end - frame_start)
                    labels[2] = (overlap_end - frame_start) / (frame_end - frame_start)
                    labels[3] = row['fc(Hz)'] / 100e6  # 归一化到0-1 (100MHz Nyquist)
                    labels[4] = row['bw(Hz)'] / 10e6  # 归一化到0-1 (10MHz最大SKNet带宽)
                    break
        
        return labels


# 2. 模型架构
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x


# 修复的物理约束层
class PhysicalConstraintLayer(nn.Module):
    def forward(self, params):
        start, end, fc, bw = params.split(1, dim=-1)

        # 时长约束 (≥10μs) - 使用归一化值
        min_duration = 10e-6 / config.duration  # 10μs占整个0.1s的比例
        duration = end - start
        duration = torch.clamp(duration, min=min_duration)
        end = start + duration

        # 带宽约束 (2kHz~10MHz) - 使用归一化值
        min_bw = 2e3 / 10e6  # 最小带宽归一化值
        max_bw = 1.0  # 最大带宽归一化值
        bw = torch.clamp(bw, min=min_bw, max=max_bw)

        # 频率范围约束 (0~50MHz) - 使用归一化值
        # yxd        min_fc = min_bw / 2 + 1e3 / 50e6
        # 频率范围约束 (0~100MHz) - 使用归一化值
        min_fc = min_bw / 2 + 1e3 / 100e6
        max_fc = 1.0 - min_bw / 2 - 1e3 / 100e6
        fc = torch.clamp(fc, min=min_fc, max=max_fc)

        return torch.cat([start, end, fc, bw], dim=-1)


class SignalTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        # 1D卷积特征提取
        self.conv_layers = nn.Sequential(
            nn.Conv1d(2, config.conv_channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(config.conv_channels, config.conv_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(config.conv_channels * 2, config.d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        # 位置编码
        self.pos_encoder = PositionalEncoding(config.d_model)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.d_model * 4,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, config.num_layers)

        # 检测头
        self.detection_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.ReLU(),
            nn.Linear(config.d_model // 2, 1),
            nn.Sigmoid()
        )

        # 回归头
        self.regression_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.ReLU(),
            nn.Linear(config.d_model // 2, 4)  # [start, end, fc, bw]
        )

        # 物理约束
        self.constraint_layer = PhysicalConstraintLayer()

    def forward(self, x):
        # x: [batch, 2, frame_size]
        batch_size = x.size(0)

        # 卷积特征提取
        conv_out = self.conv_layers(x)  # [batch, d_model, 1]
        conv_out = conv_out.squeeze(2)  # [batch, d_model]

        # 添加序列维度 (模拟时间序列)
        seq_features = conv_out.unsqueeze(1)  # [batch, 1, d_model]

        # 位置编码
        seq_features = self.pos_encoder(seq_features)

        # Transformer处理
        transformer_out = self.transformer(seq_features)  # [batch, 1, d_model]
        features = transformer_out.squeeze(1)  # [batch, d_model]

        # 检测头
        existence_prob = self.detection_head(features)

        # 回归头
        params = self.regression_head(features)

        # 应用物理约束
        constrained_params = self.constraint_layer(params)

        return existence_prob, constrained_params


# 3. 复合损失函数
def composite_loss(existence_pred, params_pred, existence_target, params_target):
    # 存在检测损失
    detect_loss = nn.BCELoss()(existence_pred.squeeze(), existence_target)

    # 回归损失 (仅当信号存在时计算)
    reg_mask = (existence_target > 0.5).float()
    if reg_mask.sum() > 0:
        # 平滑L1损失
        reg_loss = nn.SmoothL1Loss()(
            params_pred[reg_mask.bool()],
            params_target[reg_mask.bool()]
        )
    else:
        reg_loss = torch.tensor(0.0).to(existence_pred.device)

    # 物理约束惩罚项 - 使用归一化值
    start, end, fc, bw = params_pred.split(1, dim=1)
    duration = end - start
    min_duration = 10e-6 / config.duration  # 归一化最小时长
    constraint_loss = F.relu(min_duration - duration).mean()

    min_bw = 2e3 / 10e6  # 归一化最小带宽
    constraint_loss += F.relu(min_bw - bw).mean()

    total_loss = detect_loss + 0.5 * reg_loss + 0.1 * constraint_loss
    return total_loss


# 4. 训练函数
def train_model(model, train_loader, val_loader, config):
    # 创建日志文件
    log_file = open(config.log_file, "w")
    log_file.write("Epoch,Train Loss,Val Loss,Learning Rate,Time (s)\n")
    
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    
    best_val_loss = float('inf')
    train_losses, val_losses = [], []
    
    # 记录开始时间
    total_start_time = time.time()
    
    for epoch in range(config.epochs):
        epoch_start_time = time.time()
        
        # 更新监控器状态
        monitor.set_stage(f"Training Epoch {epoch+1}/{config.epochs}")
        
        # 训练阶段
        model.train()
        train_loss = 0.0
        
        # 使用进度条显示训练进度
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs} [Train]", 
                         bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
        
        for batch_idx, (frames, labels) in enumerate(train_bar):
            frames = frames.to(config.device)
            labels = labels.to(config.device)
            
            existence_target = labels[:, 0]
            params_target = labels[:, 1:]
            
            # 前向传播
            existence_pred, params_pred = model(frames)
            
            # 计算损失
            loss = composite_loss(existence_pred, params_pred, existence_target, params_target)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # 更新进度条信息
            train_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                "status": monitor.get_status()
            })
        
        # 验证阶段
        monitor.set_stage(f"Validation Epoch {epoch+1}/{config.epochs}")
        model.eval()
        val_loss = 0.0
        
        # 使用进度条显示验证进度
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{config.epochs} [Val]", 
                       bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
        
        with torch.no_grad():
            for frames, labels in val_bar:
                frames = frames.to(config.device)
                labels = labels.to(config.device)
                
                existence_target = labels[:, 0]
                params_target = labels[:, 1:]
                
                existence_pred, params_pred = model(frames)
                loss = composite_loss(existence_pred, params_pred, existence_target, params_target)
                val_loss += loss.item()
                
                # 更新进度条信息
                val_bar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "status": monitor.get_status()
                })
        
        # 计算平均损失
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        # 更新学习率
        scheduler.step()
        
        # 计算时间
        epoch_time = time.time() - epoch_start_time
        
        # 打印并记录日志
        log_msg = (f"Epoch {epoch+1}/{config.epochs} | "
                   f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                   f"LR: {scheduler.get_last_lr()[0]:.2e} | Time: {epoch_time:.2f}s")
        
        print(log_msg)
        log_file.write(f"{epoch+1},{train_loss:.4f},{val_loss:.4f},{scheduler.get_last_lr()[0]:.2e},{epoch_time:.2f}\n")
        log_file.flush()
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), config.save_path)
            print(f"Saved best model with val_loss={val_loss:.4f}")
    
    # 计算总时间
    total_time = time.time() - total_start_time
    print(f"\nTraining completed in {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    
    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.savefig('training_loss.png')
    
    # 关闭日志文件
    log_file.close()
    
    return model


# 5. 推理函数
class SignalDetector:
    def __init__(self, model_path, config):
        self.model = SignalTransformer().to(config.device)
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
        self.config = config
        self.buffer = []
        self.current_time = 0.0

    def process_file(self, file_path):
        """处理整个数据文件"""
        # 加载数据
        raw_data = np.fromfile(file_path, dtype=np.int16)
        i_data = raw_data[::2].astype(np.float32)
        q_data = raw_data[1::2].astype(np.float32)
        iq_data = i_data + 1j * q_data

        # 标准化
        iq_data = (iq_data - np.mean(iq_data)) / np.std(iq_data)

        # 分帧处理
        signals = []
        for start_idx in range(0, len(iq_data) - self.config.frame_size + 1, self.config.frame_step):
            end_idx = start_idx + self.config.frame_size
            frame_data = iq_data[start_idx:end_idx]

            # 转换为张量
            frame_tensor = torch.tensor(np.stack([frame_data.real, frame_data.imag]),
                                        dtype=torch.float32).unsqueeze(0)
            frame_tensor = frame_tensor.to(self.config.device)

            # 模型预测
            with torch.no_grad():
                existence_prob, params = self.model(frame_tensor)

            # 转换为CPU numpy
            existence_prob = existence_prob.squeeze().cpu().numpy()
            params = params.squeeze().cpu().numpy()

            # 如果检测到信号
            if existence_prob > 0.5:
                # 转换参数为实际值
                frame_duration = self.config.frame_size / self.config.sample_rate
                start_time = self.current_time + params[0] * frame_duration
                end_time = self.current_time + params[1] * frame_duration
                # yxd                fc = params[2] * 50e6  # 0-50MHz
                fc = params[2] * 100e6  # 0-100MHz
                bw = params[3] * 10e6  # 0-10MHz

                # 应用物理约束
                bw = max(2e3, min(bw, 10e6))
                duration = max(10e-6, end_time - start_time)
                end_time = start_time + duration
                # yxd                fc = max(bw/2 + 1e3, min(fc, 50e6 - bw/2 - 1e3))
                fc = max(bw / 2 + 1e3, min(fc, 100e6 - bw / 2 - 1e3))

                signals.append({
                    'start': start_time,
                    'end': end_time,
                    'fc': fc,
                    'bw': bw
                })

            # 更新时间
            self.current_time += self.config.frame_step / self.config.sample_rate

        # 后处理：合并重叠的信号块
        merged_signals = self.merge_signals(signals)
        return merged_signals

    def merge_signals(self, signals):
        """合并重叠的信号块"""
        if not signals:
            return []

        # 按开始时间排序
        signals.sort(key=lambda x: x['start'])

        merged = []
        current = signals[0]

        for signal in signals[1:]:
            # 检查是否重叠
            if signal['start'] <= current['end']:
                # 合并信号块
                current['end'] = max(current['end'], signal['end'])
                current['fc(Hz)'] = (current['fc(Hz)'] + signal['fc(Hz)']) / 2
                current['bw(Hz)'] = (current['bw(Hz)'] + signal['bw(Hz)']) / 2
            else:
                merged.append(current)
                current = signal

        merged.append(current)
        return merged


# 6. 主函数
def main():
    try:
        # 启动系统监控
        monitor.start()
        
        # 数据准备
        monitor.set_stage("Data Preparation")
        data_dir = r"C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate"
        label_dir = r"C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate"
        all_indices = list(range(50))  # 0-49    50个文件 
        
        # 划分训练集和验证集
        monitor.set_stage("Data Splitting")
        train_indices, val_indices = train_test_split(all_indices, test_size=0.1, random_state=42)
        print("train_indices=", train_indices)
        print("val_indices  =", val_indices)
        print(f"Training on {len(train_indices)} files, Validating on {len(val_indices)} files")

        # 创建数据集
        monitor.set_stage("Creating Train Dataset")
        train_dataset = SignalDataset(data_dir, label_dir, train_indices, "Train Dataset")
        
        monitor.set_stage("Creating Validation Dataset")
        val_dataset = SignalDataset(data_dir, label_dir, val_indices, "Validation Dataset")
        
        # 创建数据加载器
        monitor.set_stage("Creating DataLoaders")
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, 
                                 shuffle=True, num_workers=15, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=config.batch_size, 
                               shuffle=False, num_workers=15, pin_memory=True)
        
        print(f"DataLoaders created: Train batches={len(train_loader)}, Val batches={len(val_loader)}")

        # 创建模型
        monitor.set_stage("Model Initialization")
        model = SignalTransformer().to(config.device)

        if torch.cuda.device_count() > 1: 
            device_count = torch.cuda.device_count()
            print(f"可用GPU数量: {device_count}")
            model = nn.DataParallel(model)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        
        # 打印模型概况
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model initialized on {device}")
        print(f"Total parameters: {total_params:,} | Trainable parameters: {trainable_params:,}")

        # 训练模型
        monitor.set_stage("Training Model")
        print(f"\nStarting training for {config.epochs} epochs...")
        print(f"Using device: {config.device}")
        print(f"Training on {len(train_dataset)} frames, validating on {len(val_dataset)} frames")
        
        train_model(model, train_loader, val_loader, config)
        
        print("\nTraining completed successfully!")
        
    except Exception as e:
        # 捕获并记录异常
        error_msg = f"Error in main: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        with open("error_log.txt", "w") as f:
            f.write(error_msg)
    finally:
        # 确保监控器停止
        monitor.stop()
        print("Program completed.")
        # 显示损失曲线
        plt.show()

if __name__ == "__main__":
    main()