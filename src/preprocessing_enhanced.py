import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess():
    """Enhanced data loading and preprocessing with feature engineering"""
    
    print("📊 Loading data...")
    try:
        df = pd.read_excel("data/datacustomer_churn.xlsx.xlsx")
        print(f"✅ Data loaded successfully: {df.shape}")
    except FileNotFoundError:
        print("❌ Data file not found!")
        return None, None
    
    # Data cleaning
    print("🧹 Cleaning data...")
    
    # Handle TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    
    # Remove customer ID if exists
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)
    
    # Feature Engineering
    print("⚙️ Engineering features...")
    
    # Create new features
    if 'tenure' in df.columns and 'MonthlyCharges' in df.columns:
        df['AvgChargesPerMonth'] = df['TotalCharges'] / (df['tenure'] + 1)  # +1 to avoid division by zero
        df['TenureGroup'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72], labels=['New', 'Medium', 'Long', 'VeryLong'])
        df['ChargesGroup'] = pd.cut(df['MonthlyCharges'], bins=[0, 35, 65, 95, 150], labels=['Low', 'Medium', 'High', 'Premium'])
    
    # Handle categorical variables
    print("🏷️ Encoding categorical variables...")
    
    # Store original columns for reference
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    # Label encode categorical variables
    le_dict = {}
    for col in categorical_cols:
        if col != 'Churn':  # Don't encode target variable yet
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            le_dict[col] = le
    
    # Encode target variable
    if 'Churn' in df.columns:
        le_target = LabelEncoder()
        df['Churn'] = le_target.fit_transform(df['Churn'])
        le_dict['Churn'] = le_target
    
    # Separate features and target
    if 'Churn' in df.columns:
        X = df.drop('Churn', axis=1)
        y = df['Churn']
    else:
        print("❌ Target variable 'Churn' not found!")
        return None, None
    
    # Feature scaling
    print("📏 Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    print(f"✅ Preprocessing completed!")
    print(f"📊 Features: {X_scaled.shape[1]}")
    print(f"📈 Samples: {X_scaled.shape[0]}")
    print(f"🎯 Target distribution: {np.bincount(y)}")
    
    return X_scaled, y, le_dict, scaler

def get_feature_importance(model, feature_names):
    """Get feature importance from trained model"""
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        return importance_df
    return None

if __name__ == "__main__":
    X, y, encoders, scaler = load_and_preprocess()
    if X is not None:
        print("\n🎉 Preprocessing successful!")
        print(f"Feature columns: {list(X.columns)}")