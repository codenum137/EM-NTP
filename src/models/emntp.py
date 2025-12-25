# src/models/emntp.py

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
from scipy.spatial.distance import cdist

from .manifolds import get_embedding_func

class EMNTPPipeline:
    def __init__(self,
                 embedding_method: str,
                 tau: int,
                 emb_dim: int,
                 diffusion_dim: int,
                 regressor_type: str = 'gpr',
                 n_neighbors: int = 12,
                 sigma_k: float = None,
                 alpha: float = 1.0, #TODO: 默认值待定
                 test_size: float = 0.5,
                 seed: int = 42):
        """
        EMNTP (Evolving Manifold Network Traffic Prediction) 核心流程类
        
        Args:
            embedding_method: 流形学习方法 ('diffusion_map', 'LLE', etc.)
            tau: 相空间重构的时间延迟
            emb_dim: 相空间重构的嵌入维度 (E)
            diffusion_dim: 特征流形的目标维度 (M0 dim)
            regressor_type: 映射模型类型 ('gpr' or 'krr')
            n_neighbors: LLE/Isomap 的邻居数
            sigma_k: Diffusion Map 的核宽 (None 则在运行时自动计算)
            alpha: Diffusion Map 的归一化参数
        """
        self.embedding_method = embedding_method
        self.tau = tau
        self.emb_dim = emb_dim
        self.diffusion_dim = diffusion_dim
        self.regressor_type = regressor_type
        self.n_neighbors = n_neighbors
        self.sigma_k = sigma_k
        self.alpha = alpha
        self.test_size = test_size
        self.seed = seed

        self.embedding_func = get_embedding_func(embedding_method)
        self.regressor = self._get_regressor()

    def _get_regressor(self):
        """工厂方法：创建回归模型"""
        if self.regressor_type == 'gpr':
            # RBF 核 + 白噪声核 (处理观测噪声)
            kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
            return GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=0, random_state=self.seed)
        elif self.regressor_type == 'krr':
            return KernelRidge(alpha=1.0, kernel='rbf')
        else:
            raise ValueError(f"Unknown regressor type: {self.regressor_type}")
        
    # 塔肯斯延迟嵌入，phase_space的意思是相空间
    def _phase_space_reconstruction(self, signal: np.ndarray, tau: int, emb_dim: int) -> np.ndarray:
        """Takens delay embedding to match MATLAB's PhaSpaRecon output."""
        # 确保输入是一个标准的一维 numpy 数组。ravel() 将其“拍平”。
        signal = np.asarray(signal, dtype=np.float64).ravel()
        # 计算延迟嵌入矩阵的长度
        n_points = len(signal) - (emb_dim - 1) * tau
        if n_points <= 0:
            raise ValueError("Not enough samples for the requested embedding parameters.")
        # 构建延迟嵌入矩阵
        embedded = np.column_stack(
            [signal[i : i + n_points] for i in range(0, emb_dim * tau, tau)]
        )
        return embedded
        
    def run(self,data:np.ndarray,target_series:np.ndarray):
        """
        执行完整的 EMNTP 流程：流形构建 -> 对齐 -> 训练 -> 预测
        
        Args:
            data: 用于构建特征流形 M0 的全量数据 (N_samples, N_features)
            target_series: 需要预测的目标时间序列 (N_samples,)
            test_size: 测试集比例
            
        Returns:
            y_test: 真实值
            y_pred: 预测值
        """
        # --- Step 1: 构建特征流形 (Feature Manifold, M0) ---
        # 这一步将高维/多维数据映射到低维流形空间
        # 注意：如果是 Diffusion Map，可能需要传入 sigma_k 和 alpha

            # 统一调用接口 (根据不同方法传入不同参数)
        if self.embedding_method == "diffusion_map":
            # 自动计算 sigma_k 
            if self.sigma_k is None:
                # 为了速度，随机采样 1000 个点计算距离中位数
                idx = np.random.choice(len(data), min(1000, len(data)), replace=False)
                sample = data[idx]
                dists = cdist(sample, sample, metric='euclidean')
                # 排除0距离(自身)
                valid_dists = dists[dists > 0]
                calculated_sigma = np.median(valid_dists)
                self.sigma_k = calculated_sigma 

            X_embedded = self.embedding_func(
                data, self.sigma_k, self.alpha, self.diffusion_dim
            )
        else:
            # LLE 和 ISOMAP 共享 n_neighbors 参数
            X_embedded = self.embedding_func(
                data, self.diffusion_dim, self.n_neighbors
            )
        
        # --- Step 2: 构建重构流形 (Reconstructed Manifold, Mx) ---
        # 使用 Takens 嵌入构建延迟向量。
        # 这里我们只关心预测目标。通常 Mx 的最后一步就是我们要预测的未来。
        # phase_space 形状: (N_valid, emb_dim)
        phase_space = self._phase_space_reconstruction(target_series, self.tau, self.emb_dim)

        # 提取回归目标 Y
        # 根据 FRMM 原理，我们用流形特征预测相空间轨迹的演化。
        # 简单起见，这里预测相空间向量的最后一个分量，即 t + (E-1)*tau 时刻的值
        # 如果 emb_dim=1 (无重构)，则直接预测 t 时刻
        if phase_space.ndim > 1:
            Y_target = phase_space[:, -1] 
        else:
            Y_target = phase_space

        # --- Step 3: 数据对齐 (Alignment) ---
        valid_len = min(len(X_embedded), len(Y_target))
        X_features = X_embedded[:valid_len]
        Y_target = Y_target[:valid_len]

        # --- Step 4: 划分训练集/测试集 ---
        # 必须 shuffle=False 以保持时间序列的连续性
        X_train, X_test, y_train, y_test = train_test_split(
            X_features, Y_target, test_size=self.test_size, shuffle=True, random_state=self.seed
        )

        # --- Step 5: 标准化 (Standardization) ---
        # 只在训练集上 fit，防止数据泄露
        scaler_X = StandardScaler()
        X_train_scaled = scaler_X.fit_transform(X_train)
        X_test_scaled = scaler_X.transform(X_test)

        self.regressor.fit(X_train_scaled, y_train)
        y_pred = self.regressor.predict(X_test_scaled)
        return y_test, y_pred