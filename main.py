import itertools
import pandas as pd
import os
import time
from dataclasses import asdict

# 导入核心模块
from src.config import ExperimentConfig
from src.engine import run_experiment

def main():
    # =========================================
    # 1. 定义实验参数网格 (Grid Search Strategy)
    # =========================================
    # 您可以在这里列出所有想要测试的组合
    param_grid = {
        # --- 基础设置 ---
        "dataset_name": ["network"],  # 对应 dataloader 里的名字
        "algorithm_type": ["emntp"],  # 当前先跑通 emntp, 后续可加 "arima", "lstm"
        "seed": [42],                 # 随机种子
        "test_size": [0.5],           # 50% 测试集
        
        # --- EMNTP 核心参数 (仅当 algorithm_type='emntp' 时生效) ---
        "embedding_method": ["diffusion_map"], # 可选 "LLE", "ISOMAP"
        "tau": [7],                   # 比如: 1, 6, 12
        "embedding_dim": [14],        # 相空间维度 E
        "diffusion_dim": [14],         # 特征流形维度
        "emntp_regressor_type": ["gpr"], # 映射回归器
        
        # --- 基线参数 (仅当 algorithm_type='arima'/'lstm' 时生效) ---
        # "lstm_epochs": [50],
        # "arima_order": [(5,1,0)],
    }

    # =========================================
    # 2. 生成配置组合
    # =========================================
    # 使用 itertools.product 生成笛卡尔积 (所有参数的全排列)
    keys, values = zip(*param_grid.items())
    config_dicts = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    print(f"📋 Plan to run {len(config_dicts)} experiments.")
    print(f"   Output file: output/csv/emntp.csv")
    print("-" * 60)

    # 准备输出目录
    os.makedirs("output/csv", exist_ok=True)
    output_file = "output/csv/emntp.csv"
    
    # 如果文件存在，读取旧数据；否则创建空列表
    all_results = []
    if os.path.exists(output_file):
        try:
            # 读取旧结果是为了防止覆盖，或者您可以选择每次覆盖
            # 这里简单起见，我们每次运行都追加到 CSV，内存里只存本次的
            pass 
        except Exception:
            pass

    # =========================================
    # 3. 循环执行实验
    # =========================================
    for i, params in enumerate(config_dicts):
        print(f"\n▶️  Running Experiment {i+1}/{len(config_dicts)} ...")
        
        try:
            # 实例化配置对象 (自动校验参数字段)
            # 注意：param_grid 里的 key 必须与 ExperimentConfig 的字段名一致
            config = ExperimentConfig(**params)
            
            # 调用引擎执行
            result_metrics = run_experiment(config)
            
            # 如果运行成功 (非 None)，保存结果
            if result_metrics is not None:
                all_results.append(result_metrics)
                
                # 实时保存 (防止程序中途崩溃丢失数据)
                # mode='a': 追加模式; header: 只有文件不存在时才写表头
                df = pd.DataFrame([result_metrics])
                file_exists = os.path.isfile(output_file)
                df.to_csv(output_file, mode='a', header=not file_exists, index=False)
                
        except Exception as e:
            print(f"❌ Critical Error in Experiment {i+1}: {e}")
            # 打印完整的错误堆栈以便调试
            import traceback
            traceback.print_exc()
            continue

    print("\n" + "="*60)
    print(f"✅ All finished. Total success: {len(all_results)}/{len(config_dicts)}")

if __name__ == "__main__":
    main()