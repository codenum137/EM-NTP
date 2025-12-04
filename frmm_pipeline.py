"""Python recreation of the FRMM workflow demonstrated in MATLAB.

This script reproduces the FRMM pipeline:
1. Simulate the Lorenz system to obtain state trajectories.
2. Compute a diffusion map embedding of the trajectories.
3. Perform phase-space reconstruction via delay embedding.
4. Train a kernel ridge regressor on the embedded features.
5. Evaluate the model and visualize the embeddings and predictions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from scipy.spatial.distance import cdist
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel


@dataclass
class ExperimentConfig:
    dataset_name: str      # "traffic", "network", "lorenz"
    model_type: str        # "gpr", "krr"
    embedding_dim: int     # 关键参数 E
    tau: int               # 关键参数 tau
    diffusion_dim: int     # 扩散维度
    seed: int              # 随机种子
    alpha: float           # 扩散映射归一化参数
    sigma_k: float = None        # None 表示自动计算
    test_size: float = 0.5 # 训练测试集划分比例

def load_traffic_data():
    csv_file_path = "Real-world dataset/data/Dataset 6-Traffic speed.xlsx"
    df=pd.read_excel(csv_file_path)
    data = df.values
    return data

def load_network_data():
    data = np.load("directed-abilene-zhang-5min-over-6months-ALL-native.npz")
    data = data["trafficdemand"][:4000]
    data = data[:, ~(data == 0).all(axis=0)]
    return data

DATA_LOADERS = {
    "traffic": load_traffic_data,
    "network": load_network_data,
}

def diffusion_kernel(X: np.ndarray, sigma_k: float, alpha: float, d: int) -> np.ndarray:
    """Compute diffusion map embedding matching the MATLAB implementation."""
    if sigma_k <= 0:
        raise ValueError("sigma_k must be positive.")

    # 高斯核
    X = np.asarray(X, dtype=np.float64)
    D = cdist(X, X, metric="euclidean")
    K = np.exp(-np.square(D / sigma_k))

    # alpha归一化
    p = K.sum(axis=1, keepdims=True)
    denom_alpha = np.power(p @ p.T, alpha)
    K1 = np.divide(K, denom_alpha, out=np.zeros_like(K), where=denom_alpha != 0)

    # 对称归一化
    v = np.sqrt(K1.sum(axis=1, keepdims=True))
    denom_v = v @ v.T
    A = np.divide(K1, denom_v, out=np.zeros_like(K1), where=denom_v != 0)

    # 对于大sigma_k,构建稀疏矩阵以提高计算效率
    if sigma_k >= 0.5:
        thresh = 1e-7
        M = np.max(A)
        mask = A > (thresh * M)
        A_sparse = csr_matrix(A * mask)
        # U, S, Vt分别是左奇异向量矩阵，奇异值（按降序排列的一维数组），右奇异向量矩阵的转置
        U, S, Vt = svds(A_sparse, k=d + 1)
        sort_idx = np.argsort(S)[::-1]
        U = U[:, sort_idx]
    # 对于小sigma_k，使用完整SVD
    else:
        U, _S, _Vt = np.linalg.svd(A, full_matrices=False)

    # 用于矫正之前对称变换的变形
    normalizer = U[:, [0]] @ np.ones((1, min(U.shape[1], d + 1)))
    U = U / normalizer
    return U[:, 1 : d + 1]

# 塔肯斯延迟嵌入，phase_space的意思是相空间
def phase_space_reconstruction(signal: np.ndarray, tau: int, emb_dim: int) -> np.ndarray:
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


def align_lengths(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Trim feature/target arrays to the same number of rows."""
    n = min(len(X), len(Y))
    return X[:n], Y[:n]

def get_model(model_type: str):
    if model_type == "gpr":
        kernel = ConstantKernel(1.0) * RBF() + WhiteKernel()
        return GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2)
    elif model_type == "krr":
        from sklearn.kernel_ridge import KernelRidge
        return KernelRidge(alpha=1.0, kernel="rbf")
    else:
        raise ValueError(f"Unknown model: {model_type}")
    

def run_single_experiment(exp_config: ExperimentConfig) -> None:
    data_loader = DATA_LOADERS.get(exp_config.dataset_name)
    if data_loader is None:
        raise ValueError(f"Unknown dataset: {exp_config.dataset_name}")
    
    data = data_loader()
    
    # 标准化数据
    scaler_data = StandardScaler()
    data = scaler_data.fit_transform(data)

    # 自动计算 sigma_k (基于标准化后的数据)
    if exp_config.sigma_k is None:
        # 为了速度，随机采样 1000 个点计算距离中位数
        idx = np.random.choice(len(data), min(1000, len(data)), replace=False)
        sample = data[idx]
        dists = cdist(sample, sample, metric='euclidean')
        # 排除0距离(自身)
        valid_dists = dists[dists > 0]
        calculated_sigma = np.median(valid_dists)
        print(f"Auto-calculated sigma_k: {calculated_sigma:.4f}")
    else:
        calculated_sigma = exp_config.sigma_k

    # 2. Diffusion map embedding
    # diffusion_features是一个 (4000, 2) 的数组
    # 这里是构建机器学习的输入特征X
    diffusion_features = diffusion_kernel(
        data, calculated_sigma, exp_config.alpha, exp_config.diffusion_dim
    )

    # Phase-space reconstruction (use first Lorenz variable like MATLAB's i=1)
    # 这里是构建机器学习的学习目标Y
    # 这儿的0是指预测哪个维度（车速中是哪个观测点，网络中是哪个OD流）的数据
    phase_space = phase_space_reconstruction(
        data[:, 0], exp_config.tau, exp_config.embedding_dim
    )

    # Align lengths
    Xy, Y = align_lengths(diffusion_features, phase_space)
    target = Y[:, -1]  

    # 4. Train/test split and scaling
    X_train, X_test, y_train, y_test = train_test_split(
        Xy,
        target,
        test_size=exp_config.test_size,
        random_state=exp_config.seed,
        shuffle=True,
    )

    # 标准化
    scaler = StandardScaler()
    # 这里是fit+transform
    Z_train = scaler.fit_transform(X_train)
    # scaler 使用从训练集学到的同一个 μ 和 σ
    # 不能在我们不能在 X_test 上调用 fit()。
    # 这属于“作弊”（在考试前偷看了“模拟考卷”的统计特性）。
    # 我们必须用“练习册”的统计标准来处理“模拟考卷”。
    Z_test = scaler.transform(X_test)

    model = get_model(exp_config.model_type)

    model.fit(Z_train, y_train)
    y_pred = model.predict(Z_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    normalized_rmse = rmse / np.std(y_test)
    corr_matrix = np.corrcoef(np.column_stack((y_pred, y_test)).T)
    correlation = corr_matrix[0, 1]

    result = asdict(exp_config) # 先包含所有配置
    result['sigma_k'] = calculated_sigma  # 记录实际使用的 sigma_k
    result.update({
        "rmse": rmse,
        "correlation": correlation,
        "normalized_rmse": normalized_rmse
    })

    return result


def evaluate_model(y_test: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    normalized_rmse = rmse / np.std(y_test)
    corr_matrix = np.corrcoef(np.column_stack((y_pred, y_test)).T)
    correlation = corr_matrix[0, 1]

    print(f"RMSE: {rmse:.4f}")
    print(f"Normalized RMSE: {normalized_rmse:.4f}")
    print(f"Correlation coefficient: {correlation:.4f}")

    # Visualizations
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].scatter(
        diffusion_features[:, 0],
        diffusion_features[:, 1],
        c=np.linspace(0, 1, len(diffusion_features)),
        cmap="viridis",
        s=5,
    )
    axes[0].set_title("Diffusion Map Embedding")
    axes[0].set_xlabel("Component 1")
    axes[0].set_ylabel("Component 2")

    axes[1].plot(Y[:, 0], Y[:, 1], color="tab:orange")
    axes[1].set_title("Reconstructed Lorenz Attractor")
    axes[1].set_xlabel("Y[:,0]")
    axes[1].set_ylabel("Y[:,1]")

    axes[2].plot(
        y_test,
        label="Original",
        color=(0.46, 0.67, 0.18),
        linewidth=1.5,
    )
    axes[2].plot(
        y_pred,
        label="Predicted",
        color=(1.0, 0.4, 0.9),
        linewidth=2,
    )
    std_band = np.std(y_test)
    indices = np.arange(len(y_test))
    axes[2].fill_between(
        indices,
        y_test - std_band,
        y_test + std_band,
        color="k",
        alpha=0.2,
        label="±1 STD",
    )
    axes[2].set_xlabel("k")
    axes[2].set_ylabel("Value")
    axes[2].legend()

    plt.tight_layout()
    
    plt.savefig("output/traffic_diffusion_map.png")

def main():
    param_grid = {
        "dataset_name": ["traffic","network"],
        "model_type": ["gpr","krr"], # 论文推荐 GPR [gpr,krr]
        "embedding_dim": [10,15,20], # 论文中高维系统 E=11 [5,10,15,20]
        "tau": [1,3,5],
        "diffusion_dim": [10,15,20],
        "seed": [42,137,2024],   # 多个种子 
        "sigma_k": [None], 
        "alpha": [1.0],  
    }

    # 生成所有组合
    keys, values = zip(*param_grid.items())
    configurations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    results_file = "frmm_experiment_results.csv"
    
    print(f"Total experiments to run: {len(configurations)}")

    for i, params in enumerate(configurations):
        config = ExperimentConfig(**params)
        print(f"Running exp {i+1}/{len(configurations)}: {params}")
        
        try:
            # 运行单个实验
            metrics = run_single_experiment(config)
            
            # 转为 DataFrame 并追加到 CSV
            df = pd.DataFrame([metrics])
            # 如果文件不存在则写入表头，否则追加且不写表头
            df.to_csv(results_file, mode='a', header=not pd.io.common.file_exists(results_file), index=False)
            
        except Exception as e:
            print(f"Experiment failed: {e}")


if __name__ == "__main__":
    main()
