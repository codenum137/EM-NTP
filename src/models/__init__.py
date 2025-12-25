# src/models/__init__.py
from .emntp import EMNTPPipeline

def get_model(algorithm_type, config):
    """
    统一模型工厂
    """
    if algorithm_type == 'emntp':
        return EMNTPPipeline(
            embedding_method=config.embedding_method,
            tau=config.tau,
            emb_dim=config.embedding_dim,
            diffusion_dim=config.diffusion_dim,
            regressor_type=config.emntp_regressor_type,
            n_neighbors=config.n_neighbors,
            sigma_k=config.sigma_k,
            alpha=config.alpha,
            test_size=config.test_size,
            seed=config.seed
        )
    # elif algorithm_type == 'arima':
    #     return ARIMABaseline(order=(config.embedding_dim, 1, 0))
    # elif algorithm_type == 'lstm':
    #     return LSTMBaseline(epochs=config.lstm_epochs, input_size=1)
    # elif algorithm_type == 'gpr_baseline':
    #     return GPRBaseline()
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_type}")