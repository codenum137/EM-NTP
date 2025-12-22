import numpy as np
import pandas as pd

def load_traffic_data():
    csv_file_path = "Real-world dataset/data/Dataset 6-Traffic speed.xlsx"
    df=pd.read_excel(csv_file_path)
    data = df.values
    return data

def load_network_data(start_idx=0,length=8064):
    # 8064 = 4 周时间（5分钟间隔）
    data = np.load("directed-abilene-zhang-5min-over-6months-ALL-native.npz")
    data = data["trafficdemand"]
    end_idx = start_idx + length
    if end_idx > data.shape[0]:
        raise ValueError("Requested length exceeds available data.")
    data = data[:, ~(data == 0).all(axis=0)]
    data = data[start_idx:end_idx, :]
    # 对数变换：压缩长尾分布,使用 log1p (log(1+x)) 防止 log(0) 报错
    data = np.log1p(data)
    return data

DATA_LOADERS = {
    "traffic": load_traffic_data,
    "network": load_network_data,
}

def anal_network_data():
    network_data = load_network_data()
    print("Network data shape:", network_data.shape)
    target_idx = np.argmax(np.std(network_data, axis=0))
    representative_series = network_data[:, target_idx]
    print(representative_series)


if __name__ == "__main__":
    # traffic_data = load_traffic_data()
    # print("Traffic data shape:", traffic_data.shape)
    anal_network_data()