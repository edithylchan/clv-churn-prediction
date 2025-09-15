"""
CLV + Churn Prediction Production Pipeline
"""

from .feature_engineering import clean_data, create_features, get_modeling_features
from .clv_calculation import calculate_clv_simple, calculate_clv_discounted, clv_for_single_customer
from .modeling import ChurnModelPipeline, train_and_save_models
from .customer_scoring import CustomerScorer, score_single_customer, batch_score_customers

__version__ = "1.0.0"
__all__ = [
    'clean_data',
    'create_features', 
    'get_modeling_features',
    'calculate_clv_simple',
    'calculate_clv_discounted',
    'clv_for_single_customer',
    'ChurnModelPipeline',
    'train_and_save_models',
    'CustomerScorer',
    'score_single_customer',
    'batch_score_customers'
]