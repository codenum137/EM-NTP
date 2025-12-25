# src/models/embeddings.py
import numpy as np
from sklearn.manifold import Isomap, LocallyLinearEmbedding, SpectralEmbedding
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import svds
from scipy.sparse import csr_matrix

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

def lle_kernel(X: np.ndarray, d: int, n_neighbors: int = 12) -> np.ndarray:
    """ Compute Locally Linear Embedding (LLE) matching MATLAB's implementation.
    使用 sklearn 的 LLE 实现，速度比手写循环快几十倍。
    """
    try:
        embedding = LocallyLinearEmbedding(
            n_neighbors=n_neighbors,
            n_components=d,
            method='standard',
            eigen_solver='dense' if X.shape[0] < 2000 else 'arpack', # 大数据自动切换稀疏解法
            random_state=42,
            n_jobs=-1 # 并行计算
        )
        X_embedded = embedding.fit_transform(X)
        return X_embedded
    except Exception as e:
        print(f"LLE failed: {e}")
        # 如果 LLE 失败（如特征值不收敛），返回全 0 防止程序崩溃
        return np.zeros((X.shape[0], d))

def isomap_kernel(X: np.ndarray, d: int, n_neighbors: int = 12) -> np.ndarray:
    """
    Compute ISOMAP embedding.
    
    Args:
        X: 输入数据 (N_samples, N_features)
        d: 目标降维维度 (diffusion_dim)
        n_neighbors: 构建邻接图时的邻居数量 (关键参数)
    """
    # 1. 安全检查：数据类型转换
    X = np.asarray(X, dtype=np.float64)
    
    try:
        # 2. 初始化 ISOMAP 模型
        # 对应原理步骤：
        # - n_neighbors: 决定了"局部"有多大 (构建邻接图)
        # - n_components: 决定了最终 MDS 映射到几维
        embedding = Isomap(
            n_neighbors=n_neighbors,
            n_components=d,
            n_jobs=-1,  # 使用所有 CPU 核心加速
            metric='minkowski', # 默认欧式距离
            p=2
        )
        
        # 3. 执行拟合与转换 (Fit & Transform)
        # 这一步内部自动完成了：
        #   a. 构建 KNN 图
        #   b. 计算全图最短路径 (逼近测地距离)
        #   c. 运行 MDS (多维缩放)
        X_embedded = embedding.fit_transform(X)
        
        return X_embedded

    except Exception as e:
        print(f"⚠️ ISOMAP failed: {e}")
        # 如果图不连通 (Disconnected Graph)，ISOMAP 可能会报错
        # 返回全 0 矩阵防止程序崩溃
        return np.zeros((X.shape[0], d))
    
def laplacian_kernel(X: np.ndarray, d: int, n_neighbors: int = 12) -> np.ndarray:
    """
    Compute Laplacian Eigenmaps embedding (Spectral Embedding).
    
    Args:
        X: 输入数据 (N_samples, N_features)
        d: 目标降维维度 (diffusion_dim)
        n_neighbors: 构建邻接图时的邻居数量
    """
    X = np.asarray(X, dtype=np.float64)
    
    try:
        # 初始化模型
        # affinity='nearest_neighbors': 构建 KNN 图，这与 LLE/Isomap 的第一步一致
        # n_components: 输出的维度
        embedder = SpectralEmbedding(
            n_components=d,
            n_neighbors=n_neighbors,
            affinity='nearest_neighbors',
            n_jobs=-1,
            random_state=42
        )
        
        # 拟合与转换
        # Sklearn 会自动丢弃第 0 个特征向量（全 1 向量，对应特征值 0）
        # 返回的是第 1 到 第 d 个非零特征值对应的特征向量
        X_embedded = embedder.fit_transform(X)
        
        return X_embedded

    except Exception as e:
        print(f"⚠️ Laplacian Eigenmaps failed: {e}")
        # 如果图不连通，可能会抛出错误
        return np.zeros((X.shape[0], d))
    
def ltsa_kernel(X: np.ndarray, d: int, n_neighbors: int = 12) -> np.ndarray:
    """
    Compute LTSA embedding (Local Tangent Space Alignment).
    
    Args:
        X: 输入数据 (N_samples, N_features)
        d: 目标降维维度 (diffusion_dim)
        n_neighbors: 邻居数量 (用于构建局部切空间)
    """
    X = np.asarray(X, dtype=np.float64)
    
    try:
        # LTSA 在 sklearn 中是 LocallyLinearEmbedding 的一种变体
        # 关键参数: method='ltsa'
        embedder = LocallyLinearEmbedding(
            n_neighbors=n_neighbors,
            n_components=d,
            method='ltsa',  # <--- 核心差异在这里
            n_jobs=-1,
            random_state=42,
            eigen_solver='dense' if X.shape[0] < 2000 else 'arpack'
        )
        
        X_embedded = embedder.fit_transform(X)
        return X_embedded

    except Exception as e:
        print(f"⚠️ LTSA failed: {e}")
        # LTSA 对邻居数量很敏感，如果局部甚至无法形成切空间(如邻居共线)，会报错
        return np.zeros((X.shape[0], d))
    

# 工厂字典
EMBEDDING_REGISTRY = {
    "diffusion_map": diffusion_kernel,
    "LLE": lle_kernel,                  # 需要 n_neighbors
    "ISOMAP": isomap_kernel,            # 需要 n_neighbors
    "Laplacian": laplacian_kernel,      # 需要 n_neighbors
    "LTSA": ltsa_kernel
}

def get_embedding_func(name):
    if name not in EMBEDDING_REGISTRY:
        raise ValueError(f"Unknown embedding method: {name}")
    return EMBEDDING_REGISTRY[name]