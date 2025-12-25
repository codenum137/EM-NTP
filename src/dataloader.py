# src/dataloader.py
import numpy as np
import os
import re
import pandas as pd

from .config import ExperimentConfig

def load_traffic_data():
    csv_file_path = ExperimentConfig.data_dir +"Real-world dataset/data/Dataset 6-Traffic speed.xlsx"
    df=pd.read_excel(csv_file_path)
    data = df.values
    return data

def load_network_data(start_idx=0,length=8064):
    # 8064 = 4 周时间（5分钟间隔）
    data = np.load(ExperimentConfig.data_dir + "directed-abilene-zhang-5min-over-6months-ALL-native.npz")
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

def create_dataset():
    # 目标：
    # 1. 遍历一个指定的输入目录中的 *所有* 文件。
    # 2. 解析每一个 "txt" 格式的文件（每个文件代表一个 5 分钟的流量矩阵快照）。
    # 3. 创建两个 NumPy 数组：
    #    - `timestamps`: 形状为 (L,), 包含按时间排序的时间戳字符串（例如 '20040301-0000'）。
    #    - `trafficdemand`: 形状为 (L, N*N), 包含按时间排序的、对应的 N*N维流量向量,没有的用0填充。
    # 4. 将这两个数组保存到 *一个* 名为 'abilene_timeseries.npz' 的压缩归档文件中。
    # 定义输入目录和输出文件路径
    input_directory = ExperimentConfig.data_dir +'directed-abilene-zhang-5min-over-6months-ALL-native'  
    output_file = input_directory+'test.npz'

    # 初始化列表以存储时间戳和轨迹和节点数目
    timestamps = []
    traffic_demands = []
    N = 0  

    # 提取节点数量，时间戳，和流量矩阵的正则表达式
    node_pattern = r'([A-Za-z0-9]+)\s*\(\s*-?\d+\.?\d*\s+-?\d+\.?\d*\s*\)'
    timestamp_pattern = r'time\s*=\s*(\d{8}-\d{4})'
    # 提取需求：需求名 ( 源 目标 ) 单位 流量 UNLIMITED
    demand_pattern = r'\(\s*([A-Za-z0-9]+)\s+([A-Za-z0-9]+)\s*\)\s+\d+\s+([0-9]*\.?[0-9]+)'



    # 遍历输入目录中的所有文件
    for filename in sorted(os.listdir(input_directory)):
        if filename.endswith('.txt')==False:
            continue

        filepath = os.path.join(input_directory, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        # 提取节点数量 N
        if N == 0:
            nodes = re.findall(node_pattern, content)
            node_map = {name: idx for idx, name in enumerate(nodes)}
            N = len(nodes)
            # print(N)
        
        # 提取时间戳
        timestamp_match = re.search(timestamp_pattern, content)
        if timestamp_match:
            timestamp = timestamp_match.group(1)
            timestamps.append(timestamp)
            # print(timestamp)

        # 提取需求矩阵
        # 初始化 N*N 维流量数组
        demand_vector = np.zeros(N * N, dtype=float)

        # 提取需求并填充
        for src, dst, val in re.findall(demand_pattern, content):
            if src in node_map and dst in node_map:
                demand_vector[node_map[src] + N * node_map[dst]] = float(val)

        traffic_demands.append(demand_vector)


    # 将列表转换为 NumPy 数组
    timestamps_array = np.array(timestamps)
    print("时间戳数组形状:", timestamps_array.shape)
    traffic_demands_array = np.array(traffic_demands)
    print("流量需求数组形状:", traffic_demands_array.shape)


    # 保存为压缩归档文件
    np.savez_compressed(output_file, timestamps=timestamps_array, trafficdemand=traffic_demands_array)

def get_data_loader(type):
    if type not in DATA_LOADERS:
        raise ValueError(f"Unknown embedding method: {type}")
    return DATA_LOADERS[type]

if __name__ == "__main__":
    # traffic_data = load_traffic_data()
    # print("Traffic data shape:", traffic_data.shape)
    # anal_network_data()
    create_dataset()