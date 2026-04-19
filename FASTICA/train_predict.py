import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import FastICA
import matplotlib.pyplot as plt

class RFDataLoader(Dataset):
    def __init__(self, data_dir, label_dir, file_range=(1000, 1099)):
        self.data_dir = data_dir
        self.label_dir = label_dir
        self.file_range = file_range
        self.file_list = self._get_file_list()
        
    def _get_file_list(self):
        file_list = []
        start, end = self.file_range
        for i in range(start, end + 1):
            data_file = os.path.join(self.data_dir, f'K2T1_validate_{i:05d}.dat')
            label_file = os.path.join(self.label_dir, f'K2T1_validate_label_{i:05d}.xlsx')
            if os.path.exists(data_file) and os.path.exists(label_file):
                file_list.append((data_file, label_file))
        return file_list
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        data_file, label_file = self.file_list[idx]
        
        # 读取数据
        with open(data_file, 'rb') as f:
            data = np.fromfile(f, dtype=np.int16)
            signal = data[0::2] + 1j * data[1::2]
            
        # 读取标签并转换为字典
        label_df = pd.read_excel(label_file)
        label = {
            'modtype': label_df['modtype'].values,
            'fc': label_df['fc(Hz)'].values
        }
        
        return {
            'signal': torch.from_numpy(signal),
            'label': label,
            'fs': torch.tensor(100e6)  # 采样率
        }

class TorchFastICA:
    def __init__(self, n_components=None, max_iter=200, tol=1e-4, device='cpu'):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.device = device
        self.W = None  # 分离矩阵
        
    def _center(self, X):
        """中心化处理"""
        mean = torch.mean(X, dim=1, keepdim=True)
        return X - mean
    
    def _whiten(self, X):
        """白化处理"""
        n, m = X.shape
        
        # 计算协方差矩阵
        cov = torch.mm(X, X.t()) / m
        
        # 特征值分解
        d, E = torch.linalg.eigh(cov)
        
        # 构建白化矩阵
        D_inv_sqrt = torch.diag(1.0 / torch.sqrt(d + 1e-10))
        whitening = torch.mm(torch.mm(E, D_inv_sqrt), E.t())
        
        # 应用白化
        X_whitened = torch.mm(whitening, X)
        
        return X_whitened, whitening
    
    def _g(self, x):
        """非线性函数及其导数"""
        # 使用tanh函数
        gx = torch.tanh(x)
        g_prime_x = 1.0 - gx ** 2
        return gx, g_prime_x
    
    def fit(self, X):
        """训练FastICA模型"""
        # 转换为PyTorch张量并移至设备
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)
        
        # 转置以匹配(n_samples, n_features)
        X = X.t()
        
        # 数据中心化
        X = self._center(X)
        
        # 数据白化
        X_whitened, whitening = self._whiten(X)
        
        # 获取维度
        n, m = X_whitened.shape
        
        # 设置独立成分数量
        if self.n_components is None:
            self.n_components = n
        
        # 初始化分离矩阵
        W = torch.randn(self.n_components, n, device=self.device)
        
        # 正交化
        W, _ = torch.linalg.qr(W)
        
        # 迭代更新
        for _ in range(self.max_iter):
            W_old = W.clone()
            
            # 计算非线性函数值
            gx, g_prime_x = self._g(torch.mm(W, X_whitened))
            
            # 更新权重矩阵
            W = (torch.mm(gx, X_whitened.t()) / m - 
                 torch.diag(torch.mean(g_prime_x, dim=1)).mm(W))
            
            # 正交化
            W, _ = torch.linalg.qr(W)
            
            # 检查收敛性
            max_diff = torch.max(torch.abs(torch.abs(torch.diag(torch.mm(W, W_old.t()))) - 1.0))
            if max_diff < self.tol:
                break
        
        self.W = torch.mm(W, whitening)
        return self
    
    def transform(self, X):
        """应用分离矩阵进行信号分离"""
        if self.W is None:
            raise ValueError("模型尚未训练，请先调用fit方法")
            
        # 转换为PyTorch张量并移至设备
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)
            
        # 转置以匹配(n_samples, n_features)
        X = X.t()
        
        # 中心化
        X = self._center(X)
        
        # 分离信号
        S = torch.mm(self.W, X)
        
        return S.t().cpu().numpy()  # 返回分离后的信号

def process_signal(signal, fs, n_components=None):
    """处理单个信号文件"""
    # 提取I/Q分量
    I = np.real(signal)
    Q = np.imag(signal)
    
    # 组合信号矩阵 (n_components, n_samples)
    X = np.vstack([I, Q])
    
    # 设备选择
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 使用PyTorch实现的FastICA
    ica = TorchFastICA(n_components=n_components, device='cuda')
    ica.fit(X)
    S = ica.transform(X)
    
    return S

def main(data_dir, label_dir):
    """主函数：处理所有数据文件"""
    dataset = RFDataLoader(data_dir, label_dir)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    for i, batch in enumerate(dataloader):
        signal = batch['signal'][0].numpy()
        label = batch['label']
        fs = batch['fs'][0].item()
        
        # 确定独立成分数量（信号源数量）
        n_components = len(label['modtype'])
        
        # 处理信号
        S = process_signal(signal, fs, n_components)
        
        # 可视化结果
        plt.figure(figsize=(12, 8))
        plt.subplot(n_components + 1, 1, 1)
        plt.plot(np.abs(signal))
        plt.title('混合信号')
        
        for j in range(n_components):
            plt.subplot(n_components + 1, 1, j + 2)
            plt.plot(np.abs(S[:, j]))
            mod_type = label['modtype'][j]
            fc = label['fc'][j]
            plt.title(f'分离信号 {j+1}: {mod_type}, fc={fc/1e6:.2f} MHz')
        
        plt.tight_layout()
        plt.savefig(f'signal_separation_{i}.png')
        plt.close()
        
        print(f"完成处理文件 {i+1}/{len(dataset)}")

if __name__ == "__main__":
    # 请修改为实际数据目录
    data_dir = r"C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate"
    label_dir = r"C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate"
    
    main(data_dir, label_dir)