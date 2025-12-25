import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_selection import mutual_info_regression

from .dataloader import get_data_loader

def analyze_experiment_results():
    # 1. 加载数据
    file_path = "output/csv/frmm_experiment_results_network_log_iso.csv"  # 你的文件名
    df = pd.read_csv(file_path)

    # 2. 过滤掉失败的实验 (如果有)
    df = df.dropna(subset=['correlation', 'rmse'])
    df = df[df['dataset_name'] == 'network']  # 示例过滤条件
    df = df[(df['embedding_dim'] == 2) ]  # 示例过滤条件
    # df = df[df["tau"] <=12]

    # 3. 找出单次运行的“最高分” (仅供参考)
    best_run = df.loc[df['correlation'].idxmax()]
    print(f"🌟 单次最佳 correlation: {best_run['correlation']:.4f}")
    print(f"   参数: E={best_run['embedding_dim']}, tau={best_run['tau']}, dim={best_run['diffusion_dim']}")

    # 4. 真正重要的：按参数组合分组，看平均分
    # 定义你的超参数列 (除了 seed 以外的所有变化参数)
    param_cols = ['embedding_dim', 'tau','embedding_method'] 

    # 计算每组参数的 平均值(mean) 和 标准差(std)
    grouped = df.groupby(param_cols)[['correlation', 'rmse']].agg(['mean', 'std', 'count'])

    # 5. 找到平均性能最好的前 5 组配置
    top_configs = grouped.sort_values(('correlation', 'mean'), ascending=False)

    print("\n🏆 平均表现最好的配置：")
    print(top_configs)

def calculate_ffnn(time_series, tau, max_dim=20):
    """
    实现论文 Krakovská et al. (2015) Section 2.3 提出的 
    False First Nearest Neighbour (FFNN) 算法。
    
    核心思想：
    检查在 m 维空间的“第一最近邻”，在 m+1 维空间是否依然是“第一最近邻”。
    如果是，则是真邻居；如果不是（名次变了），则是假邻居。
    """
    data = np.array(time_series).flatten()
    N = len(data)
    
    ffnn_ratio = []
    
    # 我们需要比较 m 和 m+1，所以遍历到 max_dim
    for m in range(1, max_dim + 1):
        # ---------------------------------------------------------
        # 步骤 1: 构建 m 维 和 m+1 维的相空间
        # ---------------------------------------------------------
        # 为了公平比较，必须使用相同的有效长度
        # 随着维度增加，能用的数据点会减少。必须以最高维度为基准进行截断。
        # 论文隐含逻辑：对齐索引 t
        
        valid_len = N - (max_dim + 1) * tau # 预留足够的长度给 m+1
        if valid_len <= 0:
            raise ValueError(f"数据太短，无法支持 max_dim={max_dim}")
            
        # 构建 m 维矩阵
        Y_m = np.zeros((valid_len, m))
        for i in range(m):
            Y_m[:, i] = data[i*tau : i*tau + valid_len]
            
        # 构建 m+1 维矩阵
        Y_m_plus_1 = np.zeros((valid_len, m + 1))
        for i in range(m + 1):
            Y_m_plus_1[:, i] = data[i*tau : i*tau + valid_len]
            
        # ---------------------------------------------------------
        # 步骤 2: 在 m 维空间找最近邻 (First Nearest Neighbor)
        # ---------------------------------------------------------
        # n_neighbors=2，因为第0个邻居是它自己，第1个才是最近邻
        nbrs_m = NearestNeighbors(n_neighbors=2, algorithm='auto').fit(Y_m)
        indices_m = nbrs_m.kneighbors(Y_m, return_distance=False)
        
        # m 维空间中，第 i 个点的最近邻索引
        nn_idx_m = indices_m[:, 1]
        
        # ---------------------------------------------------------
        # 步骤 3: 在 m+1 维空间找最近邻
        # ---------------------------------------------------------
        nbrs_m1 = NearestNeighbors(n_neighbors=2, algorithm='auto').fit(Y_m_plus_1)
        indices_m1 = nbrs_m1.kneighbors(Y_m_plus_1, return_distance=False)
        
        # m+1 维空间中，第 i 个点的最近邻索引
        nn_idx_m1 = indices_m1[:, 1]
        
        # ---------------------------------------------------------
        # 步骤 4: 比较 (Rank-based criterion)
        # ---------------------------------------------------------
        # 论文 Section 2.3: "Quantify... as a percentage of cases when the nearest neighbour...
        # ceases to be the nearest neighbour... in the space of one higher dimension."
        # 如果 nn_idx_m[i] != nn_idx_m1[i]，说明最近邻换人了 -> 它是假邻居
        
        false_neighbors_count = np.sum(nn_idx_m != nn_idx_m1)
        ratio = false_neighbors_count / valid_len
        
        ffnn_ratio.append(ratio)
        print(f"Dimension {m}->{m+1}: FFNN Ratio = {ratio:.4f}")

    # 绘图
    plt.figure(figsize=(8, 5))
    dims = range(1, max_dim + 1)
    plt.plot(dims, ffnn_ratio, 's-', color='darkblue', lw=2, label='FFNN (Paper Method)')
    plt.xticks(dims)
    
    # 论文中没有固定的阈值，通常找曲线趋于平稳或接近0的拐点
    # 但一般经验是低于 10% 或 5%
    plt.axhline(0.10, color='gray', linestyle='--', alpha=0.5, label='10% Reference')
    
    plt.xlabel('Embedding Dimension (m)')
    plt.ylabel('Fraction of False First Nearest Neighbours')
    plt.title(f'FFNN Analysis (Paper Method, Tau={tau})')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"output/png/param_selector/ffnn_tau_{tau}_2th4w.png")
    # plt.show()
    
    return ffnn_ratio

def find_optimal_tau_mi(time_series, max_lag=50):
    """
    通过互信息寻找第一个极小值点作为 tau (基于启发式MI方法)。
    
    参数:
        time_series: 一维 numpy 数组 (原始数据)
        max_lag: 最大滞后时间
        
    返回:
        optimal_tau: 建议的 tau 值
    """
    y=np.array(time_series).flatten()
    N=len(y)

    if N < max_lag:
        max_lag=N-2

    mis = []

    # 计算不同滞后时间下的互信息（MI）
    for lag in range(1, max_lag + 1):
        y_lagged = y[lag:]
        y_current=y[:-lag].reshape(-1, 1)
        mi = mutual_info_regression(y_current, y_lagged, discrete_features=False)
        mis.append(mi)
    
    optimal_tau=1
    for i in range(1, len(mis)-1):
        if mis[i] < mis[i-1] and mis[i] < mis[i+1]:
            optimal_tau = i + 1
            break
    
    # 可视化互信息曲线
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, max_lag + 1), mis, 'o-',markerfacecolor='w',lw=2)
    plt.axvline(optimal_tau, color='r', linestyle='--', label=f'Optimal Tau: {optimal_tau}')
    plt.xlabel('Time Lag ($\\tau$)')
    plt.ylabel('Mutual Information (MI)')
    plt.title('Mutual Information vs Time Lag')
    plt.legend()
    plt.grid(True)
    if not os.path.exists("output/png/param_selector"):
        os.makedirs("output/png/param_selector")
    plt.savefig("output/png/param_selector/mutual_information_vs_tau_2th4w.png")
    # plt.show()
    return optimal_tau

def param_select():
    data_loader = get_data_loader('network')
    data = data_loader(8064,8064)

    # 找到方差最大（波动最剧烈、信息量最大）的那条链路
    # target_idx = np.argmax(np.std(data, axis=0))
    # representative_series = data[:, target_idx]

    # 或者直接用总流量（如果所有链路同步性很高）
    # representative_series = np.sum(data, axis=1)

    # 使用第一条链路
    representative_series = data[:, 0]
    
    # 确定 Tau
    print("正在计算最佳 Tau...")
    best_tau = find_optimal_tau_mi(representative_series)
    print(f"推荐 Tau: {best_tau}")
    
    # 确定 E
    # print(f"正在基于 Tau={best_tau} 计算最佳 E...")
    fnn_ratios = calculate_ffnn(representative_series, tau=best_tau,max_dim=30)
    # 此时你可以看着打印出的比例，或者弹出的图，来决定 E 是多少

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    计算核心评估指标: RMSE, Normalized-RMSE, Pearson Correlation
    """
    # 确保是一维数组
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # 对齐长度 (防止 ARIMA 等预测长度微小差异)
    min_len = min(len(y_true), len(y_pred))
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]
    
    # 1. RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # 2. Normalized RMSE (除以真实值的标准差)
    std_val = np.std(y_true)
    nrmse = rmse / std_val if std_val != 0 else 0.0
    
    # 3. Correlation
    if len(y_pred) < 2:
        corr = 0.0
    else:
        corr, _ = pearsonr(y_true, y_pred)
        
    return {
        "rmse": rmse,
        "nrmse": nrmse,
        "correlation": corr
    }

def save_prediction_plot(y_true, y_pred, title, filename, output_dir="output/figures"):
    """
    绘制并保存时序预测对比图
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    plt.figure(figsize=(12, 5))
    plt.plot(y_true, label='Ground Truth', color='black', alpha=0.7, linewidth=1)
    plt.plot(y_pred, label='Prediction', color='red', alpha=0.7, linewidth=1)
    
    plt.title(title)
    plt.legend()
    plt.xlabel("Time Step")
    plt.ylabel("Traffic Value")
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close() # 关闭画布释放内存


if __name__ == "__main__":
    # analyze_experiment_results()
    param_select()