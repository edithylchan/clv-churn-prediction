"""
Customer Lifetime Value (CLV) calculation functions
"""

import pandas as pd
import numpy as np

def calculate_clv_simple(monthly_revenue, estimated_months, retention_prob):
    """Simple CLV calculation: Revenue × Time × Retention"""
    return monthly_revenue * estimated_months * retention_prob

def calculate_clv_discounted(monthly_revenue, estimated_months, retention_prob, discount_rate=0.01):
    """CLV with time-value discounting and monthly survival probability"""
    if estimated_months <= 0:
        return 0
    
    total_clv = 0
    monthly_retention = retention_prob ** (1/max(estimated_months, 1))
    
    for month in range(1, int(estimated_months) + 1):
        # Probability customer is still active in this month
        prob_active = monthly_retention ** month
        # Present value of revenue in this month
        pv_revenue = monthly_revenue / ((1 + discount_rate) ** month)
        total_clv += prob_active * pv_revenue
    
    return total_clv

def estimate_remaining_months(contract_type, current_tenure, payment_method=None):
    """Estimate remaining customer months based on contract, tenure, and other factors"""
    if contract_type == 'Month-to-month':
        # More variable, depends heavily on tenure and satisfaction
        base_months = 12
        # Longer current tenure suggests higher likelihood of staying
        tenure_factor = min(current_tenure / 24, 1.0)
        # Payment method adjustment (electronic check = higher risk = shorter expected life)
        payment_adjustment = 0.8 if payment_method == 'Electronic check' else 1.0
        return base_months * (1 + tenure_factor) * payment_adjustment
    
    elif contract_type == 'One year':
        # Assume they'll likely renew for another year
        return 24
    
    else:  # Two year
        # Longer commitment suggests higher satisfaction and retention
        return 36

def calculate_customer_clv(df, discount_rate=0.01):
    """Calculate CLV for all customers in dataframe"""
    df_clv = df.copy()
    
    # Estimate remaining months for each customer
    df_clv['estimated_remaining_months'] = df_clv.apply(
        lambda row: estimate_remaining_months(
            row.get('Contract', 'Month-to-month'), 
            row['tenure'],
            row.get('PaymentMethod', None)
        ), axis=1
    )
    
    # Calculate simple CLV
    df_clv['clv_simple'] = df_clv.apply(
        lambda row: calculate_clv_simple(
            row['MonthlyCharges'], 
            row['estimated_remaining_months'], 
            row.get('retention_probability', 0.8)
        ), axis=1
    )
    
    # Calculate discounted CLV
    df_clv['clv_discounted'] = df_clv.apply(
        lambda row: calculate_clv_discounted(
            row['MonthlyCharges'], 
            row['estimated_remaining_months'], 
            row.get('retention_probability', 0.8),
            discount_rate=discount_rate
        ), axis=1
    )
    
    # Calculate historical CLV (already spent)
    df_clv['clv_historical'] = df_clv['TotalCharges']
    
    # Calculate total CLV (historical + future)
    df_clv['clv_total'] = df_clv['clv_historical'] + df_clv['clv_simple']
    
    return df_clv

def clv_for_single_customer(monthly_charges, contract, tenure, payment_method, retention_prob, discount_rate=0.01):
    """Calculate CLV for a single customer"""
    estimated_months = estimate_remaining_months(contract, tenure, payment_method)
    
    clv_simple = calculate_clv_simple(monthly_charges, estimated_months, retention_prob)
    clv_discounted = calculate_clv_discounted(monthly_charges, estimated_months, retention_prob, discount_rate)
    
    return {
        'estimated_remaining_months': estimated_months,
        'clv_simple': clv_simple,
        'clv_discounted': clv_discounted
    }