import pandas as pd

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