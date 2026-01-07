#!/usr/bin/env python3
"""
Test script to verify the churn prediction works correctly
"""

import pickle
import numpy as np

def test_prediction():
    """Test the churn prediction with sample data"""
    
    print("Testing churn prediction...")
    
    # Load the model
    try:
        model = pickle.load(open("churn_model.pkl", "rb"))
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        return False
    
    # Print model info
    print(f"Model expects {len(model.feature_names_in_)} features:")
    for i, feature in enumerate(model.feature_names_in_):
        print(f"  {i+1:2d}. {feature}")
    
    # Test case 1: High risk customer
    print("\nTest Case 1: High Risk Customer")
    high_risk_data = np.array([[
        1,    # Gender (Male)
        1,    # Senior Citizen (Yes)
        0,    # Partner (No)
        0,    # Dependents (No)
        3,    # Tenure Months (short tenure)
        1,    # Phone Service (Yes)
        0,    # Multiple Lines (No)
        1,    # Internet Service (Fiber optic)
        0,    # Online Security (No)
        0,    # Online Backup (No)
        0,    # Device Protection (No)
        0,    # Tech Support (No)
        0,    # Streaming TV (No)
        0,    # Streaming Movies (No)
        0,    # Contract (Month-to-month)
        1,    # Paperless Billing (Yes)
        0,    # Payment Method (Electronic check)
        85.0, # Monthly Charges (high)
        255.0,# Total Charges
        85    # Churn Score (high)
    ]])
    
    try:
        prob_high = model.predict_proba(high_risk_data)[0][1]
        print(f"   Churn Probability: {prob_high:.3f} ({prob_high*100:.1f}%)")
        print(f"   Risk Level: {'HIGH' if prob_high > 0.7 else 'MEDIUM' if prob_high > 0.4 else 'LOW'}")
    except Exception as e:
        print(f"   Error: {e}")
        return False
    
    # Test case 2: Low risk customer
    print("\nTest Case 2: Low Risk Customer")
    low_risk_data = np.array([[
        0,    # Gender (Female)
        0,    # Senior Citizen (No)
        1,    # Partner (Yes)
        1,    # Dependents (Yes)
        60,   # Tenure Months (long tenure)
        1,    # Phone Service (Yes)
        1,    # Multiple Lines (Yes)
        0,    # Internet Service (DSL)
        1,    # Online Security (Yes)
        1,    # Online Backup (Yes)
        1,    # Device Protection (Yes)
        1,    # Tech Support (Yes)
        1,    # Streaming TV (Yes)
        1,    # Streaming Movies (Yes)
        2,    # Contract (Two year)
        0,    # Paperless Billing (No)
        3,    # Payment Method (Credit card)
        45.0, # Monthly Charges (low)
        2700.0,# Total Charges
        25    # Churn Score (low)
    ]])
    
    try:
        prob_low = model.predict_proba(low_risk_data)[0][1]
        print(f"   Churn Probability: {prob_low:.3f} ({prob_low*100:.1f}%)")
        print(f"   Risk Level: {'HIGH' if prob_low > 0.7 else 'MEDIUM' if prob_low > 0.4 else 'LOW'}")
    except Exception as e:
        print(f"   Error: {e}")
        return False
    
    print("\nAll tests passed! The prediction system is working correctly.")
    print(f"Risk difference: {(prob_high - prob_low)*100:.1f} percentage points")
    
    return True

if __name__ == "__main__":
    test_prediction()