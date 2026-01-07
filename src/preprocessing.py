import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess():
    df = pd.read_excel("data/datacustomer_churn.xlsx.xlsx")

    # Convert Total Charges to numeric
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"].fillna(df["Total Charges"].median(), inplace=True)

    # Drop unnecessary columns
    columns_to_drop = ["CustomerID", "Count", "Country", "State", "City", "Zip Code", 
                       "Lat Long", "Latitude", "Longitude", "Churn Label", "Churn Reason", "CLTV"]
    df.drop(columns_to_drop, axis=1, inplace=True, errors='ignore')

    # Encode categorical variables
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        if col != "Churn Value":  # Don't encode the target variable yet
            df[col] = le.fit_transform(df[col])

    # Use Churn Value as target (it's already numeric)
    X = df.drop("Churn Value", axis=1)
    y = df["Churn Value"]

    return X, y
