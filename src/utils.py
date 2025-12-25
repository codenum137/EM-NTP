# src/utils.py
import numpy as np
import random
import os

def set_seed(seed: int = 42):
    """固定所有随机种子，确保实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # try:
    #     torch.manual_seed(seed)
    #     if torch.cuda.is_available():
    #         torch.cuda.manual_seed_all(seed)
    #         torch.backends.cudnn.deterministic = True
    # except ImportError:
    #     pass # 如果没装 PyTorch，跳过

def create_sliding_window(data: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    """
    为监督学习 (LSTM/GPR-Baseline) 创建滑动窗口数据
    X: [t-w, ..., t-1]
    y: [t]
    """
    data = np.asarray(data).flatten()
    n_samples = len(data) - window_size
    
    if n_samples <= 0:
        raise ValueError("Data too short for the requested window size.")
        
    X = []
    y = []
    for i in range(n_samples):
        X.append(data[i : i + window_size])
        y.append(data[i + window_size])
        
    return np.array(X), np.array(y)

def standardize_data(train_data: np.ndarray, test_data: np.ndarray):
    """
    标准化的正确姿势：只在训练集上 fit，在测试集上 transform。
    防止数据泄露。
    """
    from sklearn.preprocessing import StandardScaler
    
    # 转换为 2D 数组以适应 sklearn API
    train_reshaped = train_data.reshape(-1, 1)
    test_reshaped = test_data.reshape(-1, 1)
    
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_reshaped).flatten()
    test_scaled = scaler.transform(test_reshaped).flatten()
    
    return train_scaled, test_scaled, scaler