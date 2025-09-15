"""
Feature engineering pipeline for customer churn prediction
"""

import pandas as pd
import numpy as np

def clean_data(df):
    """Basic data cleaning"""
    df_clean = df.copy()
    
    # Fix TotalCharges data type
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0)
    
    # Create binary target variable
    df_clean['Churn_Binary'] = df_clean['Churn'].map({'Yes': 1, 'No': 0})
    
    return df_clean

def create_features(df):
    """Comprehensive feature engineering function"""
    df_features = df.copy()
    
    # 1. Binary categorical encoding
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
    for col in binary_cols:
        df_features[col + '_Binary'] = df_features[col].map({'Yes': 1, 'No': 0})
    
    # 2. Contract type encoding (risk-based approach)
    df_features['Contract_MonthToMonth'] = (df_features['Contract'] == 'Month-to-month').astype(int)
    df_features['Contract_OneYear'] = (df_features['Contract'] == 'One year').astype(int)
    df_features['Contract_TwoYear'] = (df_features['Contract'] == 'Two year').astype(int)
    
    # Contract commitment score (higher = more committed)
    contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
    df_features['Contract_Commitment_Score'] = df_features['Contract'].map(contract_map)
    
    # 3. Payment method encoding
    df_features['Payment_ElectronicCheck'] = (df_features['PaymentMethod'] == 'Electronic check').astype(int)
    df_features['Payment_MailedCheck'] = (df_features['PaymentMethod'] == 'Mailed check').astype(int)
    df_features['Payment_BankTransfer'] = (df_features['PaymentMethod'] == 'Bank transfer (automatic)').astype(int)
    df_features['Payment_CreditCard'] = (df_features['PaymentMethod'] == 'Credit card (automatic)').astype(int)
    
    # Payment automation feature
    auto_payments = ['Bank transfer (automatic)', 'Credit card (automatic)']
    df_features['Payment_AutoPay'] = df_features['PaymentMethod'].isin(auto_payments).astype(int)
    
    # 4. Internet service encoding
    df_features['Internet_Fiber'] = (df_features['InternetService'] == 'Fiber optic').astype(int)
    df_features['Internet_DSL'] = (df_features['InternetService'] == 'DSL').astype(int)
    df_features['Internet_None'] = (df_features['InternetService'] == 'No').astype(int)
    
    # 5. Service count and bundle features
    service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    
    # Total services count
    df_features['Services_Count'] = 0
    for col in service_cols:
        df_features['Services_Count'] += (df_features[col] == 'Yes').astype(int)
    
    # Service category features
    security_services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport']
    entertainment_services = ['StreamingTV', 'StreamingMovies']
    
    df_features['Security_Services_Count'] = sum((df_features[col] == 'Yes').astype(int) for col in security_services)
    df_features['Entertainment_Services_Count'] = sum((df_features[col] == 'Yes').astype(int) for col in entertainment_services)
    
    # Service penetration ratio
    df_features['Service_Penetration'] = df_features['Services_Count'] / len(service_cols)
    
    # 6. Financial features
    # Average charges per month of tenure
    df_features['AvgChargesPerMonth'] = df_features['TotalCharges'] / (df_features['tenure'] + 1)
    
    # Charges growth ratio (current vs historical average)
    df_features['ChargesGrowthRatio'] = df_features['MonthlyCharges'] / (df_features['AvgChargesPerMonth'] + 1)
    
    # Monthly charges percentile
    df_features['MonthlyCharges_Percentile'] = df_features['MonthlyCharges'].rank(pct=True)
    
    # Charges per service (value consciousness)
    df_features['ChargesPerService'] = df_features['MonthlyCharges'] / (df_features['Services_Count'] + 1)
    
    # 7. Tenure-based features
    # Tenure groups
    df_features['Tenure_Group'] = pd.cut(df_features['tenure'], 
                                        bins=[0, 6, 12, 24, 48, 72], 
                                        labels=['Very_New', 'New', 'Growing', 'Mature', 'Loyal'])
    
    # Binary tenure features
    df_features['Tenure_VeryNew'] = (df_features['tenure'] <= 6).astype(int)
    df_features['Tenure_New'] = ((df_features['tenure'] > 6) & (df_features['tenure'] <= 12)).astype(int)
    df_features['Tenure_Established'] = (df_features['tenure'] > 24).astype(int)
    
    # Tenure-contract alignment
    def tenure_contract_alignment(row):
        if row['Contract'] == 'Month-to-month':
            return row['tenure']
        elif row['Contract'] == 'One year':
            return min(row['tenure'], 12) / 12
        else:  # Two year
            return min(row['tenure'], 24) / 24
    
    df_features['Tenure_Contract_Alignment'] = df_features.apply(tenure_contract_alignment, axis=1)
    
    # 8. Family and demographic features
    # Family status composite
    df_features['Family_Status'] = 0
    df_features.loc[df_features['Partner'] == 'Yes', 'Family_Status'] += 1
    df_features.loc[df_features['Dependents'] == 'Yes', 'Family_Status'] += 1
    
    # Single customer flag (higher churn risk)
    df_features['Single_Customer'] = ((df_features['Partner'] == 'No') & (df_features['Dependents'] == 'No')).astype(int)
    
    # Family with dependents (lowest churn risk)
    df_features['Family_With_Dependents'] = ((df_features['Partner'] == 'Yes') & (df_features['Dependents'] == 'Yes')).astype(int)
    
    # Senior customer features
    df_features['Senior_Single'] = (df_features['SeniorCitizen'] == 1) & (df_features['Single_Customer'] == 1)
    df_features['Senior_Single'] = df_features['Senior_Single'].astype(int)
    
    # 9. Service complexity and engagement features
    # Total service complexity score
    df_features['Service_Complexity'] = (
        df_features['PhoneService_Binary'] + 
        df_features['Internet_Fiber'] * 2 +  # Fiber is more complex
        df_features['Internet_DSL'] * 1 +
        df_features['Services_Count']
    )
    
    # Premium customer indicator (high service, high payment)
    high_charges = df_features['MonthlyCharges'] > df_features['MonthlyCharges'].quantile(0.75)
    high_services = df_features['Services_Count'] >= 3
    df_features['Premium_Customer'] = (high_charges & high_services).astype(int)
    
    # Basic customer indicator (low engagement)
    low_charges = df_features['MonthlyCharges'] < df_features['MonthlyCharges'].quantile(0.25)
    low_services = df_features['Services_Count'] <= 1
    df_features['Basic_Customer'] = (low_charges & low_services).astype(int)
    
    return df_features

def get_modeling_features():
    """Return the list of features used for modeling"""
    return [
        # Demographics
        'SeniorCitizen', 'Partner_Binary', 'Dependents_Binary', 
        'Family_Status', 'Single_Customer', 'Senior_Single',
        
        # Tenure and loyalty
        'tenure', 'Tenure_VeryNew', 'Tenure_New', 'Tenure_Established',
        'Tenure_Contract_Alignment',
        
        # Financial
        'MonthlyCharges', 'TotalCharges', 'AvgChargesPerMonth',
        'ChargesGrowthRatio', 'MonthlyCharges_Percentile', 'ChargesPerService',
        
        # Contract and payment
        'Contract_MonthToMonth', 'Contract_Commitment_Score',
        'Payment_ElectronicCheck', 'Payment_AutoPay',
        
        # Services
        'Internet_Fiber', 'Services_Count', 'Security_Services_Count',
        'Entertainment_Services_Count', 'Service_Penetration',
        'Service_Complexity', 'Premium_Customer', 'Basic_Customer'
    ]