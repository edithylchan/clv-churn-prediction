"""
Real-time customer scoring and segmentation system
"""

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from .clv_calculation import clv_for_single_customer
from .feature_engineering import clean_data, create_features

class CustomerScorer:
    def __init__(self, model_dir='data/models'):
        self.model_dir = model_dir
        self.churn_model = None
        self.scaler = None
        self.feature_columns = None
        self.model_info = None
        self.is_loaded = False
        
        # Default segmentation thresholds
        self.churn_threshold = 0.5
        self.clv_threshold = 1500  # Will be updated when models are loaded
        
    def load_models(self, timestamp='latest'):
        """Load trained models and preprocessing components"""
        try:
            # Load model info
            self.model_info = joblib.load(f'{self.model_dir}/best_model_info_{timestamp}.pkl')
            
            # Load best model
            self.churn_model = joblib.load(f'{self.model_dir}/churn_model_best_{timestamp}.pkl')
            
            # Load preprocessing components
            self.scaler = joblib.load(f'{self.model_dir}/feature_scaler_{timestamp}.pkl')
            self.feature_columns = joblib.load(f'{self.model_dir}/feature_columns_{timestamp}.pkl')
            
            self.is_loaded = True
            print(f"Models loaded successfully")
            print(f"Best model: {self.model_info['best_model_name']} (AUC: {self.model_info['best_model_auc']:.3f})")
            
        except Exception as e:
            print(f"Error loading models: {e}")
            print("Make sure you've trained and saved models first using modeling.py")
            raise
    
    def set_segmentation_thresholds(self, churn_threshold=0.5, clv_threshold=None):
        """Set custom segmentation thresholds"""
        self.churn_threshold = churn_threshold
        if clv_threshold is not None:
            self.clv_threshold = clv_threshold
    
    def predict_churn_probability(self, customer_data):
        """Predict churn probability for customer"""
        if not self.is_loaded:
            raise ValueError("Models must be loaded first")
        
        # Prepare data
        if isinstance(customer_data, dict):
            df_customer = pd.DataFrame([customer_data])
        else:
            df_customer = customer_data.copy()
        
        # Apply feature engineering
        df_clean = clean_data(df_customer)
        df_features = create_features(df_clean)
        
        # Extract features
        X = df_features[self.feature_columns]
        
        # Apply scaling if model requires it
        if self.model_info['best_model_name'] == 'Logistic Regression':
            X = self.scaler.transform(X)
        
        # Predict
        churn_probability = self.churn_model.predict_proba(X)[:, 1]
        
        return churn_probability
    
    def assign_customer_segment(self, churn_prob, clv):
        """Assign customer to risk-value segment"""
        if churn_prob >= self.churn_threshold and clv >= self.clv_threshold:
            return 'High Risk, High Value'  # Retention Target
        elif churn_prob >= self.churn_threshold and clv < self.clv_threshold:
            return 'High Risk, Low Value'   # Optional Offer
        elif churn_prob < self.churn_threshold and clv >= self.clv_threshold:
            return 'Low Risk, High Value'   # Upsell Target
        else:
            return 'Low Risk, Low Value'    # Monitor
    
    def get_recommended_action(self, segment):
        """Get recommended action based on customer segment"""
        action_map = {
            'High Risk, High Value': 'Premium Retention Offer',
            'High Risk, Low Value': 'Basic Retention Offer',
            'Low Risk, High Value': 'Upsell Campaign',
            'Low Risk, Low Value': 'Monitor'
        }
        return action_map.get(segment, 'Monitor')
    
    def calculate_priority_score(self, churn_prob, clv):
        """Calculate priority score (risk-weighted value)"""
        return churn_prob * clv
    
    def score_customer_complete(self, customer_data):
        """Complete customer scoring pipeline"""
        if not self.is_loaded:
            self.load_models()
        
        # Extract basic customer info
        if isinstance(customer_data, dict):
            customer_id = customer_data.get('customerID', 'Unknown')
            monthly_charges = customer_data.get('MonthlyCharges', 0)
            tenure = customer_data.get('tenure', 0)
            contract = customer_data.get('Contract', 'Month-to-month')
            payment_method = customer_data.get('PaymentMethod', None)
        else:
            customer_id = customer_data['customerID'].iloc[0] if 'customerID' in customer_data.columns else 'Unknown'
            monthly_charges = customer_data['MonthlyCharges'].iloc[0]
            tenure = customer_data['tenure'].iloc[0]
            contract = customer_data['Contract'].iloc[0]
            payment_method = customer_data['PaymentMethod'].iloc[0] if 'PaymentMethod' in customer_data.columns else None
        
        # Predict churn probability
        churn_prob = self.predict_churn_probability(customer_data)
        if isinstance(churn_prob, np.ndarray):
            churn_prob = churn_prob[0]
        
        retention_prob = 1 - churn_prob
        
        # Calculate CLV
        clv_metrics = clv_for_single_customer(
            monthly_charges, contract, tenure, payment_method, retention_prob
        )
        
        # Assign segment and action
        segment = self.assign_customer_segment(churn_prob, clv_metrics['clv_simple'])
        action = self.get_recommended_action(segment)
        priority_score = self.calculate_priority_score(churn_prob, clv_metrics['clv_simple'])
        
        return {
            'customer_id': customer_id,
            'churn_probability': round(churn_prob, 3),
            'retention_probability': round(retention_prob, 3),
            'clv_simple': round(clv_metrics['clv_simple'], 2),
            'clv_discounted': round(clv_metrics['clv_discounted'], 2),
            'estimated_remaining_months': round(clv_metrics['estimated_remaining_months'], 1),
            'customer_segment': segment,
            'recommended_action': action,
            'priority_score': round(priority_score, 2),
            'monthly_charges': monthly_charges,
            'tenure': tenure,
            'contract': contract,
            'scoring_timestamp': datetime.now().isoformat()
        }
    
    def score_multiple_customers(self, customers_df):
        """Score multiple customers efficiently"""
        if not self.is_loaded:
            self.load_models()
        
        results = []
        for _, customer in customers_df.iterrows():
            customer_dict = customer.to_dict()
            score = self.score_customer_complete(customer_dict)
            results.append(score)
        
        return pd.DataFrame(results)
    
    def get_high_risk_customers(self, customers_df, top_n=None):
        """Get top N highest risk customers"""
        scores_df = self.score_multiple_customers(customers_df)
        
        # Sort by priority score (risk-weighted value)
        high_risk = scores_df.sort_values('priority_score', ascending=False)
        
        if top_n:
            high_risk = high_risk.head(top_n)
        
        return high_risk
    
    def generate_segment_summary(self, customers_df):
        """Generate summary statistics by customer segment"""
        scores_df = self.score_multiple_customers(customers_df)
        
        summary = scores_df.groupby('customer_segment').agg({
            'customer_id': 'count',
            'clv_simple': ['mean', 'sum'],
            'churn_probability': 'mean',
            'priority_score': ['mean', 'sum'],
            'monthly_charges': 'mean',
            'tenure': 'mean'
        }).round(2)
        
        summary.columns = ['Count', 'Avg_CLV', 'Total_CLV', 'Avg_Churn_Prob', 
                          'Avg_Priority', 'Total_Priority', 'Avg_Monthly', 'Avg_Tenure']
        
        return summary

# Convenience functions for single customer scoring
def score_single_customer(customer_data, model_dir='data/models'):
    """Quick function to score a single customer"""
    scorer = CustomerScorer(model_dir)
    scorer.load_models()
    return scorer.score_customer_complete(customer_data)

def batch_score_customers(customers_df, model_dir='data/models'):
    """Score multiple customers"""
    scorer = CustomerScorer(model_dir)
    scorer.load_models()
    return scorer.score_multiple_customers(customers_df)

# Example usage
if __name__ == "__main__":
    # Example customer data
    sample_customer = {
        'customerID': 'TEST-001',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'No',
        'tenure': 12,
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 75.0,
        'TotalCharges': 900.0,
        'PhoneService': 'Yes',
        'MultipleLines': 'Yes',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes'
    }
    
    try:
        result = score_single_customer(sample_customer)
        print("Customer Scoring Results:")
        print("-" * 40)
        for key, value in result.items():
            print(f"{key}: {value}")
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you've trained and saved models first using modeling.py")