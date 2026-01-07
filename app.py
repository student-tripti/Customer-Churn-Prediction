import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
}
.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 1rem;
    border-radius: 10px;
    color: white;
    text-align: center;
    margin: 0.5rem 0;
}
.prediction-box {
    border: 2px solid #1f77b4;
    border-radius: 15px;
    padding: 20px;
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    margin: 20px 0;
}
</style>
""", unsafe_allow_html=True)

# Load model and data
@st.cache_resource
def load_model():
    return pickle.load(open("churn_model.pkl", "rb"))

@st.cache_data
def load_data():
    try:
        df = pd.read_excel("data/customer_churn.xlsx")
        # Map column names to expected names
        df = df.rename(columns={
            'Tenure Months': 'tenure',
            'Monthly Charges': 'MonthlyCharges', 
            'Total Charges': 'TotalCharges',
            'Churn Label': 'Churn'
        })
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
        return df
    except FileNotFoundError:
        st.error("❌ Data file 'customer_churn.xlsx' not found in data/ folder")
        return None
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        return None

model = load_model()
df = load_data()

# Sidebar navigation
st.sidebar.markdown("## 🎯 Navigation")
page = st.sidebar.selectbox(
    "Choose Page",
    ["🏠 Dashboard", "🔮 Prediction", "📈 Analytics", "📊 Data Explorer", "ℹ️ About"]
)

# Main Dashboard
if page == "🏠 Dashboard":
    st.markdown('<h1 class="main-header">🎯 Customer Churn Analytics Dashboard</h1>', unsafe_allow_html=True)
    
    if df is not None:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(
                f'<div class="metric-card"><h3>{len(df):,}</h3><p>Total Customers</p></div>',
                unsafe_allow_html=True
            )
        
        with col2:
            churn_rate = (df['Churn'].value_counts().get('Yes', 0) / len(df) * 100)
            st.markdown(
                f'<div class="metric-card"><h3>{churn_rate:.1f}%</h3><p>Churn Rate</p></div>',
                unsafe_allow_html=True
            )
        
        with col3:
            avg_monthly = df['MonthlyCharges'].mean()
            st.markdown(
                f'<div class="metric-card"><h3>${avg_monthly:.0f}</h3><p>Avg Monthly Charges</p></div>',
                unsafe_allow_html=True
            )
        
        with col4:
            avg_tenure = df['tenure'].mean()
            st.markdown(
                f'<div class="metric-card"><h3>{avg_tenure:.0f}</h3><p>Avg Tenure (months)</p></div>',
                unsafe_allow_html=True
            )
        
        st.markdown("---")
        
        # Interactive charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Churn Distribution")
            churn_counts = df['Churn'].value_counts()
            fig = px.pie(
                values=churn_counts.values,
                names=churn_counts.index,
                title="Customer Churn Distribution",
                color_discrete_sequence=['#00cc96', '#ef553b']
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("💰 Revenue Impact")
            revenue_by_churn = df.groupby('Churn')['MonthlyCharges'].sum()
            fig = px.bar(
                x=revenue_by_churn.index,
                y=revenue_by_churn.values,
                title="Monthly Revenue by Churn Status",
                color=revenue_by_churn.values,
                color_continuous_scale='viridis'
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.error("❌ Data file not found. Please ensure the data file exists.")

# Prediction Page
elif page == "🔮 Prediction":
    st.markdown('<h1 class="main-header">🔮 Customer Churn Prediction</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Customer Information")
        
        # Basic customer info
        col1a, col1b = st.columns(2)
        with col1a:
            gender = st.selectbox("👤 Gender", ["Male", "Female"])
            senior = st.selectbox("👴 Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("💑 Partner", ["No", "Yes"])
            dependents = st.selectbox("👨‍👩‍👧‍👦 Dependents", ["No", "Yes"])
        
        with col1b:
            phone_service = st.selectbox("📞 Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("📱 Multiple Lines", ["No", "Yes"])
            paperless_billing = st.selectbox("📄 Paperless Billing", ["Yes", "No"])
        
        # Service details
        st.subheader("🌐 Service Details")
        col2a, col2b = st.columns(2)
        with col2a:
            internet_service = st.selectbox("🌐 Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("🔒 Online Security", ["No", "Yes"])
            online_backup = st.selectbox("💾 Online Backup", ["No", "Yes"])
            device_protection = st.selectbox("🛡️ Device Protection", ["No", "Yes"])
        
        with col2b:
            tech_support = st.selectbox("🔧 Tech Support", ["No", "Yes"])
            streaming_tv = st.selectbox("📺 Streaming TV", ["No", "Yes"])
            streaming_movies = st.selectbox("🎬 Streaming Movies", ["No", "Yes"])
        
        # Financial details
        st.subheader("💰 Financial Details")
        tenure = st.slider("📅 Tenure (months)", 0, 72, 12, help="How long the customer has been with us")
        monthly = st.slider("💳 Monthly Charges ($)", 20.0, 150.0, 70.0, help="Customer's monthly bill amount")
        total = st.slider("💰 Total Charges ($)", 20.0, 9000.0, 500.0, help="Total amount charged to customer")
        
        contract_type = st.selectbox("📋 Contract Type", ["Month-to-month", "One year", "Two year"])
        payment_method = st.selectbox("💳 Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
        
        predict_btn = st.button("🎯 Predict Churn Risk", type="primary")
    
    with col2:
        st.subheader("📊 Prediction Results")
        
        if predict_btn:
            # Encode all categorical inputs
            gender_encoded = 0 if gender == "Female" else 1
            senior_encoded = 1 if senior == "Yes" else 0
            partner_encoded = 1 if partner == "Yes" else 0
            dependents_encoded = 1 if dependents == "Yes" else 0
            phone_encoded = 1 if phone_service == "Yes" else 0
            multiple_lines_encoded = 1 if multiple_lines == "Yes" else 0
            internet_encoded = 0 if internet_service == "DSL" else (1 if internet_service == "Fiber optic" else 2)
            online_security_encoded = 1 if online_security == "Yes" else 0
            online_backup_encoded = 1 if online_backup == "Yes" else 0
            device_protection_encoded = 1 if device_protection == "Yes" else 0
            tech_support_encoded = 1 if tech_support == "Yes" else 0
            streaming_tv_encoded = 1 if streaming_tv == "Yes" else 0
            streaming_movies_encoded = 1 if streaming_movies == "Yes" else 0
            contract_encoded = 0 if contract_type == "Month-to-month" else (1 if contract_type == "One year" else 2)
            paperless_encoded = 1 if paperless_billing == "Yes" else 0
            payment_encoded = 0 if payment_method == "Electronic check" else (
                1 if payment_method == "Mailed check" else (
                2 if payment_method == "Bank transfer" else 3))
            
            # Calculate churn score based on risk factors
            churn_score = 50  # Base score
            if contract_type == "Month-to-month": churn_score += 20
            if payment_method == "Electronic check": churn_score += 15
            if internet_service == "Fiber optic": churn_score += 10
            if tenure < 12: churn_score += 15
            if monthly > 80: churn_score += 10
            churn_score = min(churn_score, 100)  # Cap at 100
            
            # Create feature array in the exact order expected by the model
            data = np.array([[
                gender_encoded,  # Gender
                senior_encoded,  # Senior Citizen
                partner_encoded,  # Partner
                dependents_encoded,  # Dependents
                tenure,  # Tenure Months
                phone_encoded,  # Phone Service
                multiple_lines_encoded,  # Multiple Lines
                internet_encoded,  # Internet Service
                online_security_encoded,  # Online Security
                online_backup_encoded,  # Online Backup
                device_protection_encoded,  # Device Protection
                tech_support_encoded,  # Tech Support
                streaming_tv_encoded,  # Streaming TV
                streaming_movies_encoded,  # Streaming Movies
                contract_encoded,  # Contract
                paperless_encoded,  # Paperless Billing
                payment_encoded,  # Payment Method
                monthly,  # Monthly Charges
                total,  # Total Charges
                churn_score  # Churn Score
            ]])
            
            prob = model.predict_proba(data)[0][1]
            
            # Create prediction visualization
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = prob * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Churn Risk %"},
                delta = {'reference': 50},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgreen"},
                        {'range': [30, 70], 'color': "yellow"},
                        {'range': [70, 100], 'color': "red"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk assessment
            if prob > 0.7:
                st.error("🚨 **HIGH RISK** - Immediate action required!")
                st.markdown("""
                **Recommended Actions:**
                - 📞 Personal call from retention team
                - 💰 Offer 20-30% discount
                - 📋 Upgrade to annual contract
                - 🎁 Provide loyalty rewards
                """)
            elif prob > 0.4:
                st.warning("⚠️ **MEDIUM RISK** - Monitor closely")
                st.markdown("""
                **Recommended Actions:**
                - 📧 Send retention email campaign
                - 💳 Offer payment plan flexibility
                - 📞 Schedule check-in call
                """)
            else:
                st.success("✅ **LOW RISK** - Customer likely to stay")
                st.markdown("""
                **Recommended Actions:**
                - 😊 Continue excellent service
                - 🎯 Cross-sell opportunities
                - 📝 Collect feedback for improvement
                """)

# Analytics Page
elif page == "📈 Analytics":
    st.markdown('<h1 class="main-header">📈 Advanced Analytics</h1>', unsafe_allow_html=True)
    
    if df is not None:
        tab1, tab2, tab3 = st.tabs(["📊 Churn Drivers", "🔍 Segment Analysis", "📈 Trends"])
        
        with tab1:
            st.subheader("🎯 Key Churn Drivers")
            
            # Churn by contract type
            col1, col2 = st.columns(2)
            
            with col1:
                if 'Contract' in df.columns:
                    contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
                    fig = px.bar(
                        contract_churn,
                        title="Churn Rate by Contract Type",
                        color_discrete_sequence=['#00cc96', '#ef553b']
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Contract data not available")
            
            with col2:
                # Tenure vs Churn
                fig = px.box(
                    df, x='Churn', y='tenure',
                    title="Tenure Distribution by Churn",
                    color='Churn',
                    color_discrete_sequence=['#00cc96', '#ef553b']
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.subheader("🔍 Customer Segmentation")
            
            # Payment method analysis
            if 'PaymentMethod' in df.columns:
                payment_churn = pd.crosstab(df['PaymentMethod'], df['Churn'], normalize='index') * 100
                fig = px.bar(
                    payment_churn,
                    title="Churn Rate by Payment Method",
                    color_discrete_sequence=['#00cc96', '#ef553b']
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Payment method data not available")
        
        with tab3:
            st.subheader("📈 Monthly Charges vs Churn")
            
            fig = px.histogram(
                df, x='MonthlyCharges', color='Churn',
                title="Monthly Charges Distribution by Churn Status",
                nbins=30,
                color_discrete_sequence=['#00cc96', '#ef553b']
            )
            st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.error("❌ Data file not found. Please ensure the data file exists.")

# Data Explorer Page
elif page == "📊 Data Explorer":
    st.markdown('<h1 class="main-header">📊 Data Explorer</h1>', unsafe_allow_html=True)
    
    if df is not None:
        st.subheader("📋 Dataset Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Dataset Shape:**", df.shape)
            st.write("**Missing Values:**")
            st.write(df.isnull().sum())
        
        with col2:
            st.write("**Data Types:**")
            st.write(df.dtypes)
        
        st.subheader("🔍 Raw Data")
        st.dataframe(df.head(100), use_container_width=True)
        
        st.subheader("📊 Statistical Summary")
        st.write(df.describe())
    
    else:
        st.error("❌ Data file not found. Please ensure the data file exists.")

# About Page
elif page == "ℹ️ About":
    st.markdown('<h1 class="main-header">ℹ️ About This Application</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    ## 🎯 Customer Churn Analytics Platform
    
    This application provides comprehensive customer churn analysis and prediction capabilities.
    
    ### 🚀 Features:
    - **Real-time Churn Prediction**: Predict customer churn probability
    - **Interactive Dashboard**: Key metrics and visualizations
    - **Advanced Analytics**: Deep dive into churn drivers
    - **Data Explorer**: Examine raw data and statistics
    
    ### 🛠️ Technology Stack:
    - **Frontend**: Streamlit
    - **Machine Learning**: Scikit-learn
    - **Visualization**: Plotly, Seaborn
    - **Data Processing**: Pandas, NumPy
    
    ### 📊 Model Information:
    - **Algorithm**: Random Forest Classifier
    - **Features**: Tenure, Monthly Charges, Total Charges, and more
    - **Accuracy**: ~85% on test data
    
    ---
    
    **Built with ❤️ for better customer retention**
    """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Info")
st.sidebar.info(f"Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
st.sidebar.markdown("**Model**: Random Forest")
st.sidebar.markdown("**Features**: 3 main predictors")
st.sidebar.markdown("**Accuracy**: High performance")