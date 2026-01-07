import pandas as pd
import os

def test_data_loading():
    """Test if the data file can be loaded successfully"""
    
    # Check if data directory exists
    if not os.path.exists("data"):
        print("'data' directory not found")
        return False
    
    # Check if data file exists
    data_file = "data/customer_churn.xlsx"
    if not os.path.exists(data_file):
        print(f"Data file '{data_file}' not found")
        return False
    
    try:
        # Try to load the data
        print("Loading data file...")
        df = pd.read_excel(data_file)
        
        print("Data loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Check for required columns
        required_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"Missing required columns: {missing_cols}")
        else:
            print("All required columns present")
        
        return True
        
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        return False

if __name__ == "__main__":
    test_data_loading()