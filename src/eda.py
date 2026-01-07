import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)

def load_and_clean_data():
    """Load and clean the dataset"""
    df = pd.read_excel("data/datacustomer_churn.xlsx.xlsx")
    
    # Clean TotalCharges column
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    
    return df

def basic_info(df):
    """Display basic dataset information"""
    print("=" * 50)
    print("📊 DATASET OVERVIEW")
    print("=" * 50)
    print(f"Dataset Shape: {df.shape}")
    print(f"Missing Values: {df.isnull().sum().sum()}")
    print(f"Duplicate Rows: {df.duplicated().sum()}")
    
    print("\n📈 CHURN DISTRIBUTION:")
    churn_dist = df["Churn"].value_counts(normalize=True) * 100
    print(churn_dist)
    
    print(f"\n💰 REVENUE METRICS:")
    print(f"Average Monthly Charges: ${df['MonthlyCharges'].mean():.2f}")
    print(f"Average Total Charges: ${df['TotalCharges'].mean():.2f}")
    print(f"Average Tenure: {df['tenure'].mean():.1f} months")

def create_churn_visualizations(df):
    """Create comprehensive churn analysis visualizations"""
    
    # 1. Overall Churn Distribution
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Churn Distribution', 'Churn by Gender', 
                       'Churn by Contract Type', 'Churn by Internet Service'),
        specs=[[{"type": "pie"}, {"type": "bar"}],
               [{"type": "bar"}, {"type": "bar"}]]
    )
    
    # Pie chart for overall churn
    churn_counts = df['Churn'].value_counts()
    fig.add_trace(go.Pie(labels=churn_counts.index, values=churn_counts.values,
                        name="Churn"), row=1, col=1)
    
    # Bar charts for categorical analysis
    gender_churn = pd.crosstab(df['gender'], df['Churn'], normalize='index') * 100
    fig.add_trace(go.Bar(x=gender_churn.index, y=gender_churn['Yes'],
                        name="Churn Rate by Gender"), row=1, col=2)
    
    contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
    fig.add_trace(go.Bar(x=contract_churn.index, y=contract_churn['Yes'],
                        name="Churn Rate by Contract"), row=2, col=1)
    
    internet_churn = pd.crosstab(df['InternetService'], df['Churn'], normalize='index') * 100
    fig.add_trace(go.Bar(x=internet_churn.index, y=internet_churn['Yes'],
                        name="Churn Rate by Internet"), row=2, col=2)
    
    fig.update_layout(height=800, showlegend=False, title_text="Customer Churn Analysis Dashboard")
    fig.show()

def analyze_numerical_features(df):
    """Analyze numerical features and their relationship with churn"""
    
    # Create subplots for numerical analysis
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Tenure analysis
    sns.boxplot(data=df, x='Churn', y='tenure', ax=axes[0,0])
    axes[0,0].set_title('Tenure Distribution by Churn Status')
    
    # Monthly charges analysis
    sns.boxplot(data=df, x='Churn', y='MonthlyCharges', ax=axes[0,1])
    axes[0,1].set_title('Monthly Charges Distribution by Churn Status')
    
    # Total charges analysis
    sns.boxplot(data=df, x='Churn', y='TotalCharges', ax=axes[1,0])
    axes[1,0].set_title('Total Charges Distribution by Churn Status')
    
    # Correlation heatmap
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    df_encoded = df.copy()
    df_encoded['Churn_encoded'] = df_encoded['Churn'].map({'Yes': 1, 'No': 0})
    
    corr_matrix = df_encoded[numeric_cols + ['Churn_encoded']].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1,1])
    axes[1,1].set_title('Feature Correlation Matrix')
    
    plt.tight_layout()
    plt.show()

def service_analysis(df):
    """Analyze different services and their impact on churn"""
    
    # Services columns
    service_cols = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 
                   'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                   'StreamingTV', 'StreamingMovies']
    
    # Calculate churn rates for each service
    churn_rates = {}
    for service in service_cols:
        if service in df.columns:
            churn_rate = pd.crosstab(df[service], df['Churn'], normalize='index')['Yes'] * 100
            churn_rates[service] = churn_rate
    
    # Create visualization
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for i, (service, rates) in enumerate(churn_rates.items()):
        if i < len(axes):
            rates.plot(kind='bar', ax=axes[i], color=['skyblue', 'lightcoral', 'lightgreen'])
            axes[i].set_title(f'Churn Rate by {service}')
            axes[i].set_ylabel('Churn Rate (%)')
            axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()

def payment_analysis(df):
    """Analyze payment methods and their relationship with churn"""
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Payment method analysis
    payment_churn = pd.crosstab(df['PaymentMethod'], df['Churn'], normalize='index') * 100
    payment_churn['Yes'].plot(kind='bar', ax=axes[0], color='coral')
    axes[0].set_title('Churn Rate by Payment Method')
    axes[0].set_ylabel('Churn Rate (%)')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Paperless billing analysis
    paperless_churn = pd.crosstab(df['PaperlessBilling'], df['Churn'], normalize='index') * 100
    paperless_churn['Yes'].plot(kind='bar', ax=axes[1], color='lightblue')
    axes[1].set_title('Churn Rate by Paperless Billing')
    axes[1].set_ylabel('Churn Rate (%)')
    
    plt.tight_layout()
    plt.show()

def customer_segmentation(df):
    """Create customer segments and analyze churn patterns"""
    
    # Create customer segments
    df['Segment'] = 'Standard'
    df.loc[(df['tenure'] < 12) & (df['MonthlyCharges'] > 70), 'Segment'] = 'New High-Value'
    df.loc[(df['tenure'] >= 24) & (df['MonthlyCharges'] < 50), 'Segment'] = 'Loyal Budget'
    df.loc[(df['tenure'] >= 24) & (df['MonthlyCharges'] >= 70), 'Segment'] = 'Loyal Premium'
    df.loc[(df['tenure'] < 12) & (df['MonthlyCharges'] <= 70), 'Segment'] = 'New Standard'
    
    # Analyze segments
    segment_analysis = df.groupby('Segment').agg({
        'Churn': lambda x: (x == 'Yes').mean() * 100,
        'MonthlyCharges': 'mean',
        'TotalCharges': 'mean',
        'tenure': 'mean'
    }).round(2)
    
    print("\n🎯 CUSTOMER SEGMENTATION ANALYSIS:")
    print("=" * 50)
    print(segment_analysis)
    
    # Visualize segment churn rates
    plt.figure(figsize=(12, 6))
    segment_churn = df.groupby('Segment')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
    
    bars = plt.bar(segment_churn.index, segment_churn.values, 
                   color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#ff99cc'])
    plt.title('Churn Rate by Customer Segment', fontsize=16, fontweight='bold')
    plt.ylabel('Churn Rate (%)', fontsize=12)
    plt.xlabel('Customer Segment', fontsize=12)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def main():
    """Main function to run all analyses"""
    print("🚀 Starting Customer Churn Analysis...")
    
    # Load data
    df = load_and_clean_data()
    
    # Basic information
    basic_info(df)
    
    # Create visualizations
    print("\n📊 Creating visualizations...")
    
    # Churn analysis
    create_churn_visualizations(df)
    
    # Numerical features analysis
    analyze_numerical_features(df)
    
    # Services analysis
    service_analysis(df)
    
    # Payment analysis
    payment_analysis(df)
    
    # Customer segmentation
    customer_segmentation(df)
    
    print("\n✅ Analysis completed successfully!")
    print("📈 Key insights generated for business decision making.")

if __name__ == "__main__":
    main()