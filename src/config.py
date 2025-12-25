from dataclasses import asdict, dataclass
from typing import Tuple

@dataclass
class ExperimentConfig:
    algorithm_type: str                 # "FRMM" or "LSTM"
    # lstm_epochs: int                    # LSTM 专用
    # arima_order: Tuple[int,int,int]     # ARIMA 专用
    dataset_name: str                   # "traffic", "network", "lorenz"
    embedding_method: str               # 默认方法
    emntp_regressor_type: str           # "gpr", "krr"
    embedding_dim: int                  # 关键参数 E
    tau: int                            # 关键参数 tau
    diffusion_dim: int                  # 扩散维度
    seed: int                           # 随机种子
    n_neighbors: int = 12              # LLE/Isomap 的邻居数
    data_dir:str = "./data/"        # 数据目录
    alpha: float  = 1.0                      # 扩散映射归一化参数
    data_start_index: int = 8064        # 数据切片起始位置
    data_length: int = 8064             # 数据切片长度
    sigma_k: float = None               # None 表示自动计算
    test_size: float = 0.5              # 训练测试集划分比例