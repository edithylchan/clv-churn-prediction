"""
Model training and management pipeline
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import xgboost as xgb
import joblib
import os
from datetime import datetime

from .feature_engineering import clean_data, create_features, get_modeling_features

class ChurnModelPipeline:
    def __init__(self):
        self.models = {}
        self.scaler = None
        self.feature_columns = None
        self.is_trained = False
        self.best_model_name = None
        self.results = {}
        
    def prepare_data(self, df):
        """Prepare data for modeling"""
        # Clean data
        df_clean = clean_data(df)
        
        # Create features
        df_features = create_features(df_clean)
        
        # Get modeling features
        self.feature_columns = get_modeling_features()
        
        # Extract features and target
        X = df_features[self.feature_columns]
        y = df_features['Churn_Binary']
        
        return X, y, df_features
    
    def train_models(self, df, test_size=0.2, random_state=42):
        """Train multiple models and select the best one"""
        print('Preparing data for training...')
        X, y, df_features = self.prepare_data(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f'Data split: Training {X_train.shape}, Testing {X_test.shape}')
        
        # Define models
        models_config = {
            'Logistic Regression': {
                'model': LogisticRegression(random_state=random_state, max_iter=1000),
                'use_scaling': True
            },
            'Random Forest': {
                'model': RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1),
                'use_scaling': False
            },
            'XGBoost': {
                'model': xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=random_state,
                    eval_metric='logloss'
                ),
                'use_scaling': False
            }
        }
        
        # Train and evaluate models
        print('Training and evaluating models...')
        for name, config in models_config.items():
            print(f'Training {name}...')
            
            model = config['model']
            use_scaling = config['use_scaling']
            
            # Select appropriate data
            if use_scaling:
                X_train_model = X_train_scaled
                X_test_model = X_test_scaled
            else:
                X_train_model = X_train
                X_test_model = X_test
            
            # Train model
            model.fit(X_train_model, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_model)
            y_pred_proba = model.predict_proba(X_test_model)[:, 1]
            
            # Calculate metrics
            auc_score = roc_auc_score(y_test, y_pred_proba)
            accuracy = model.score(X_test_model, y_test)
            
            # Cross-validation
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
            cv_auc = cross_val_score(model, X_train_model, y_train, cv=cv, scoring='roc_auc')
            
            # Store results
            self.results[name] = {
                'model': model,
                'auc_score': auc_score,
                'accuracy': accuracy,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'use_scaling': use_scaling,
                'cv_auc_mean': cv_auc.mean(),
                'cv_auc_std': cv_auc.std()
            }
            
            print(f'  AUC Score: {auc_score:.3f}')
            print(f'  Accuracy: {accuracy:.3f}')
            print(f'  CV AUC: {cv_auc.mean():.3f} (+/- {cv_auc.std() * 2:.3f})')
        
        # Select best model
        self.best_model_name = max(self.results.keys(), key=lambda k: self.results[k]['auc_score'])
        best_auc = self.results[self.best_model_name]['auc_score']
        print(f'\nBest Model: {self.best_model_name} (AUC: {best_auc:.3f})')
        
        self.is_trained = True
        
        return {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'df_features': df_features
        }
    
    def get_best_model(self):
        """Get the best trained model"""
        if not self.is_trained:
            raise ValueError("Models must be trained first")
        return self.results[self.best_model_name]['model']
    
    def predict_churn_probability(self, customer_data):
        """Predict churn probability for new customer(s)"""
        if not self.is_trained:
            raise ValueError("Models must be trained first")
        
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
        
        # Get best model and its configuration
        best_model = self.get_best_model()
        use_scaling = self.results[self.best_model_name]['use_scaling']
        
        # Apply scaling if needed
        if use_scaling:
            X = self.scaler.transform(X)
        
        # Predict
        probabilities = best_model.predict_proba(X)[:, 1]
        
        return probabilities
    
    def save_models(self, model_dir='data/models', timestamp=None):
        """Save trained models and preprocessing components"""
        if not self.is_trained:
            raise ValueError("No trained models to save")
        
        os.makedirs(model_dir, exist_ok=True)
        
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save all models
        for name, result in self.results.items():
            model_filename = name.lower().replace(' ', '_')
            joblib.dump(result['model'], f'{model_dir}/churn_model_{model_filename}_{timestamp}.pkl')
        
        # Save preprocessing components
        joblib.dump(self.scaler, f'{model_dir}/feature_scaler_{timestamp}.pkl')
        joblib.dump(self.feature_columns, f'{model_dir}/feature_columns_{timestamp}.pkl')
        
        # Save best model info
        best_model_info = {
            'best_model_name': self.best_model_name,
            'best_model_auc': self.results[self.best_model_name]['auc_score'],
            'timestamp': timestamp,
            'feature_columns': self.feature_columns
        }
        joblib.dump(best_model_info, f'{model_dir}/best_model_info_{timestamp}.pkl')
        
        # Save latest versions
        best_model = self.get_best_model()
        model_filename = self.best_model_name.lower().replace(' ', '_')
        joblib.dump(best_model, f'{model_dir}/churn_model_best_latest.pkl')
        joblib.dump(self.scaler, f'{model_dir}/feature_scaler_latest.pkl')
        joblib.dump(self.feature_columns, f'{model_dir}/feature_columns_latest.pkl')
        joblib.dump(best_model_info, f'{model_dir}/best_model_info_latest.pkl')
        
        print(f"Models saved with timestamp: {timestamp}")
        print(f"Best model ({self.best_model_name}) saved as 'churn_model_best_latest.pkl'")
        return timestamp
    
    def load_models(self, model_dir='data/models', timestamp='latest'):
        """Load trained models"""
        try:
            # Load model info
            model_info = joblib.load(f'{model_dir}/best_model_info_{timestamp}.pkl')
            self.best_model_name = model_info['best_model_name']
            self.feature_columns = model_info['feature_columns']
            
            # Load best model
            best_model = joblib.load(f'{model_dir}/churn_model_best_{timestamp}.pkl')
            
            # Load preprocessing
            self.scaler = joblib.load(f'{model_dir}/feature_scaler_{timestamp}.pkl')
            
            # Recreate results structure for best model
            self.results[self.best_model_name] = {
                'model': best_model,
                'auc_score': model_info['best_model_auc'],
                'use_scaling': self.best_model_name == 'Logistic Regression'
            }
            
            self.is_trained = True
            print(f"Models loaded from {model_dir} (timestamp: {timestamp})")
            print(f"Best model: {self.best_model_name} (AUC: {model_info['best_model_auc']:.3f})")
        except Exception as e:
            print(f"Error loading models: {e}")
            raise

def train_and_save_models(data_path, model_dir='data/models'):
    """Complete training pipeline"""
    # Load data
    df = pd.read_csv(data_path)
    print(f"Loaded data: {df.shape}")
    
    # Initialize pipeline
    pipeline = ChurnModelPipeline()
    
    # Train models
    training_results = pipeline.train_models(df)
    
    # Save models
    timestamp = pipeline.save_models(model_dir)
    
    print("\nTraining completed successfully!")
    return pipeline, training_results

if __name__ == "__main__":
    # Example usage
    pipeline, results = train_and_save_models('data/raw/WA_FnUseC_TelcoCustomerChurn.csv')