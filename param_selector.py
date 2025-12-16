# param_selector.py
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_selection import mutual_info_regression

def calculate_fnn(data, tau, max_dim=15, R_tol=15.0, A_tol=2.0):
    """
    实现论文中的 Kennel 算法计算虚假最近邻比例 [cite: 121]。
    """
    # ... (在此处填入我上一条回复中的 FNN 代码) ...
    return fnn_ratios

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
    plt.savefig("output/png/param_selector/mutual_information_vs_tau.png")
    # plt.show()
    return optimal_tau


if __name__ == "__main__":
    data = np.load("directed-abilene-zhang-5min-over-6months-ALL-native.npz")
    data = data["trafficdemand"][:5000]
    data = data[:, ~(data == 0).all(axis=0)]
    data = np.log1p(data)
    
    # 2. 确定 Tau
    print("正在计算最佳 Tau...")
    best_tau = find_optimal_tau_mi(data)
    print(f"推荐 Tau: {best_tau}")
    
    # 3. 确定 E
    # print(f"正在基于 Tau={best_tau} 计算最佳 E...")
    # fnn_ratios = calculate_fnn(sample_series, tau=best_tau)
    # 此时你可以看着打印出的比例，或者弹出的图，来决定 E 是多少