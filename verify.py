import numpy as np
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from scipy.signal import periodogram
import pandas as pd

# 1. 数据加载与预处理 (复用您的逻辑)
def load_and_preprocess():
    print("正在加载数据...")
    try:
        data = np.load("directed-abilene-zhang-5min-over-6months-ALL-native.npz")
        # 加载全部数据以进行全面分析，不仅是前5000
        raw_data = data["trafficdemand"]
        
        # 清洗：只保留有效列
        valid_mask = ~(raw_data == 0).all(axis=0)
        data_clean = raw_data[:, valid_mask]
        
        # Log 变换 (保持与 pipeline 一致)
        data_log = np.log1p(data_clean)
        
        # 选取方差最大的链路 (最具代表性)
        target_idx = np.argmax(np.std(data_log, axis=0))
        timeseries = data_log[:, target_idx]
        
        print(f"数据加载完成。分析对象：链路索引 {target_idx}, 总长度 {len(timeseries)}")
        return timeseries
    except FileNotFoundError:
        print("错误：找不到 .npz 数据文件，请确保文件在当前目录下。")
        return None

def analyze_characteristics(series):
    # 创建画布
    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    plt.subplots_adjust(hspace=0.4)
    
    # --- 验证 1: 高频采样效应 (直接观察微观平滑度) ---
    # 我们只取一天的数据 (288个点) 来观察局部细节
    zoom_len = 288 
    axes[0].plot(series[:zoom_len], 'b.-', linewidth=1.5, markersize=8)
    axes[0].set_title(f"1. Micro-Observation (First 24 Hours / {zoom_len} points)", fontsize=14)
    axes[0].set_xlabel("Time Step (5 min)")
    axes[0].set_ylabel("Log Traffic")
    axes[0].grid(True, alpha=0.3)
    axes[0].text(0.02, 0.9, "Hypothesis: Smooth transitions without jumps\n-> High Frequency Sampling", 
                 transform=axes[0].transAxes, bbox=dict(facecolor='white', alpha=0.8))

    # --- 验证 2: 长记忆性与红噪声 (自相关函数 ACF) ---
    # 计算并绘制 ACF，Lag 设置为 100 (约8小时)
    plot_acf(series, lags=100, ax=axes[1], title="2. Autocorrelation Function (ACF) - Memory Check")
    axes[1].set_xlabel("Lag (tau)")
    axes[1].set_ylabel("Autocorrelation")
    axes[1].grid(True, alpha=0.3)
    # 标记红噪声特征
    axes[1].text(0.4, 0.8, "Slow Decay (Long Tail)\n-> Red Noise / Long Memory", 
                 transform=axes[1].transAxes, bbox=dict(facecolor='yellow', alpha=0.3))
    # 标记高相关性
    acf_val_1 = pd.Series(series).autocorr(lag=1)
    axes[1].annotate(f'Lag-1 AC: {acf_val_1:.3f}', xy=(1, acf_val_1), xytext=(10, acf_val_1+0.1),
                     arrowprops=dict(facecolor='red', shrink=0.05))

    # --- 验证 3: 频域特征 (功率谱密度 PSD) ---
    # 红噪声的特征是功率谱随频率增加而下降 (1/f^2 噪声)
    f, Pxx = periodogram(series)
    axes[2].semilogy(f, Pxx, 'g-', alpha=0.8)
    axes[2].set_title("3. Power Spectral Density (PSD) - Frequency Check", fontsize=14)
    axes[2].set_xlabel("Frequency")
    axes[2].set_ylabel("Power (Log Scale)")
    axes[2].grid(True, which="both", alpha=0.3)
    axes[2].text(0.02, 0.1, "High power at Low Freq -> Trends/Memory\nLow power at High Freq -> Smoothness", 
                 transform=axes[2].transAxes, bbox=dict(facecolor='white', alpha=0.8))

    # 保存结果
    output_path = "output/png/verify/data_verification_dashboard.png"
    plt.savefig(output_path)
    print(f"验证图表已保存至: {output_path}")
    plt.show()

if __name__ == "__main__":
    ts = load_and_preprocess()
    if ts is not None:
        analyze_characteristics(ts)