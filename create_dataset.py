#
# GitHub Copilot:
#
# 任务：请为我编写一个 Python 脚本，用于处理已解压的 Abilene (SNDlib) "native" 格式数据集，为 FRMM 机器学习实验做准备。
#
# 目标：
# 1. 遍历一个指定的输入目录中的 *所有* 文件。
# 2. 解析每一个 "txt" 格式的文件（每个文件代表一个 5 分钟的流量矩阵快照）。
# 3. 创建两个 NumPy 数组：
#    - `timestamps`: 形状为 (L,), 包含按时间排序的时间戳字符串（例如 '20040301-0000'）。
#    - `trafficdemand`: 形状为 (L, N*N), 包含按时间排序的、对应的 N*N维流量向量,没有的用0填充。
# 4. 将这两个数组保存到 *一个* 名为 'abilene_timeseries.npz' 的压缩归档文件中。
#

import os
import re
import numpy as np

# 定义输入目录和输出文件路径
input_directory = 'directed-abilene-zhang-5min-over-6months-ALL-native'  
output_file = input_directory+'.npz'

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