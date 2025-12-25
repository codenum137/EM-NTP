import numpy as np
import time
from dataclasses import asdict

from sklearn.discriminant_analysis import StandardScaler

# 导入我们之前写好的模块
from .config import ExperimentConfig
from .dataloader import get_data_loader
from .models import get_model
from .analysis import calculate_metrics
from .utils import set_seed

def run_experiment(config: ExperimentConfig) -> dict:
    """
    单次实验的执行引擎。
    负责：加载数据 -> 初始化模型 -> 训练预测 -> 计算指标
    """
    # 1. 设置随机种子 (确保可复现)
    set_seed(config.seed)
    
    # 2. 加载数据
    # 注意：这里加载的是全量数据，后续会根据 test_size 划分
    try:
        # 假设 dataloader 返回的是 (N, Features)
        data_loader = get_data_loader(config.dataset_name)
        raw_data = data_loader(config.data_start_index, config.data_length)
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return None

    # 提取目标序列 (假设预测第一列，或者根据需求修改)
    # EMNTP 需要全量特征数据 (M0) 和目标序列 (Mx)
    # 如果是单变量预测，data 和 target_series 其实是一样的
    target_series = raw_data[:, 0] if raw_data.ndim > 1 else raw_data
    
    # 3. 初始化模型
    try:
        model = get_model(config.algorithm_type, config)
    except ValueError as e:
        print(f"❌ Model initialization failed: {e}")
        return None

    print(f"🚀 Running {config.algorithm_type} | Method: {config.embedding_method} | Tau: {config.tau} | E: {config.embedding_dim}")
    
    start_time = time.time()
    y_test_true = None
    y_pred = None

    # =========================================
    # 分支 A: EMNTP (原有代码重构路径)
    # =========================================
    if config.algorithm_type == 'emntp':
        # EMNTP 内部封装了复杂的流形构建和对齐逻辑，直接调用 run
        # 注意：EMNTPPipeline.run 内部已经处理了 train_test_split (shuffle=False)
        scaler_data = StandardScaler()
        data = scaler_data.fit_transform(raw_data)

        y_test_true, y_pred = model.run(
            data=data, 
            target_series=target_series, 
        )

    # =========================================
    # 分支 B: Baselines (ARIMA, LSTM, GPR等)
    # =========================================
    else:
        pass
        # 1. 准备监督学习数据 (Sliding Window)
        # 窗口大小通常等于嵌入维度 E (或者 E*tau，取决于定义)
        # 这里为了公平对比，我们使用 config.embedding_dim 作为窗口长度
        # window_size = config.embedding_dim
        
        # X, y = create_sliding_window(target_series, window_size)
        
        # 2. 划分训练/测试集 (严格按照时间顺序切分，shuffle=False)
        # split_idx = int(len(X) * (1 - config.test_size))
        
        # X_train, X_test = X[:split_idx], X[split_idx:]
        # y_train, y_test_true = y[:split_idx], y[split_idx:]
        
        # 3. 数据标准化 (防止泄露)
        # X_train_s, X_test_s, scaler_X = standardize_data(X_train, X_test)
        
        # 注意：通常不对 y 进行缩放，或者缩放后需要反归一化。
        # 为了指标计算的物理意义，这里建议对 y 保持原样，或者在预测后反归一化。
        # 简单起见，基线模型直接学习原始 y (ARIMA不需要缩放，LSTM/GPR可能需要)
        # 如果需要对 y 缩放，请在 utils 里加对应逻辑。这里暂且保持 y 原样。

        # 4. 训练与预测
        # model.fit(X_train_s, y_train)
        # y_pred = model.predict(X_test_s)

    # =========================================
    # 通用后处理
    # =========================================
    elapsed_time = time.time() - start_time
    
    # 4. 计算指标
    if y_test_true is not None and y_pred is not None:
        metrics = calculate_metrics(y_test_true, y_pred)
        
        # 汇总结果
        result = asdict(config) # 包含所有配置参数
        result.update(metrics)  # 添加 rmse, correlation 等
        result['elapsed_time'] = elapsed_time
        
        print(f"   ✅ Done in {elapsed_time:.2f}s | RMSE: {metrics['rmse']:.4f} | Corr: {metrics['correlation']:.4f}")
        return result
    else:
        print("❌ Experiment failed to produce predictions.")
        return None