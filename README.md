# 🎯 Customer Churn Analysis & Prediction

A comprehensive machine learning solution for predicting customer churn and analyzing retention patterns. This project combines advanced analytics with an interactive dashboard to help businesses identify at-risk customers and implement targeted retention strategies.

## 🚀 Key Features

- **🔮 Churn Prediction**: ML-powered individual customer risk assessment
- **📊 Interactive Dashboard**: Real-time analytics and visualizations
- **📈 Advanced Analytics**: Deep dive into churn drivers and patterns
- **🎯 Customer Segmentation**: Automated customer grouping and analysis
- **💡 Actionable Insights**: Specific retention recommendations
- **🔍 Data Explorer**: Interactive filtering and exploration tools

## 📋 Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Model Performance](#model-performance)
- [Features](#features)
- [Dashboard Overview](#dashboard-overview)
- [Technical Details](#technical-details)
- [Contributing](#contributing)

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd "Customer Churn Analysis"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare the data**
   - Ensure `customer_churn.xlsx` is in the `data/` folder
   - The dataset should contain customer information with churn labels

4. **Train the model** (optional - pre-trained model included)
   ```bash
   python src/train_model.py
   ```

## 🚀 Usage

### Running the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

### Running Analysis Scripts

**Exploratory Data Analysis:**
```bash
python src/eda.py
```

**Model Training:**
```bash
python src/train_model.py
```

**Model Evaluation:**
```bash
python src/evaluate_model.py
```

## 📁 Project Structure

```
Customer Churn Analysis/
├── data/
│   └── customer_churn.xlsx    # Dataset
├── src/
│   ├── eda.py                          # Exploratory Data Analysis
│   ├── preprocessing.py                # Data preprocessing
│   ├── preprocessing_enhanced.py       # Enhanced preprocessing
│   ├── train_model.py                  # Model training
│   ├── train_model_enhanced.py         # Enhanced model training
│   └── evaluate_model.py               # Model evaluation
├── app.py                              # Main Streamlit dashboard
├── app_enhanced.py                     # Enhanced dashboard version
├── churn_model.pkl                     # Trained model (generated)
├── requirements.txt                    # Dependencies
└── README.md                           # Project documentation
```

## 🎯 Model Performance

### Algorithm: Random Forest Classifier

**Model Configuration:**
- **Algorithm**: Random Forest Classifier
- **Features**: 20 engineered features including demographics, services, and financial data
- **Preprocessing**: Label encoding for categorical variables
- **Risk Scoring**: Custom churn score calculation

**Key Metrics:**
- ✅ High accuracy in churn prediction
- 🎯 Balanced precision and recall
- 📊 Feature importance analysis
- 🔄 Robust cross-validation performance

### Feature Engineering

**Primary Features (20 total):**
- **Demographics**: Gender, Senior Citizen, Partner, Dependents
- **Services**: Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies
- **Account**: Tenure, Contract Type, Paperless Billing, Payment Method
- **Financial**: Monthly Charges, Total Charges
- **Risk Score**: Custom calculated churn risk score

## 🎨 Dashboard Overview

### 🏠 Main Dashboard
- **Key Metrics**: Total customers, churn rate, revenue metrics
- **Churn Distribution**: Interactive pie charts and visualizations
- **Revenue Impact**: Analysis of churn impact on business

### 🔮 Prediction Engine
- **Individual Predictions**: Real-time churn risk assessment with 20 input features
- **Risk Gauge**: Interactive gauge visualization (0-100%)
- **Smart Risk Scoring**: Custom algorithm combining multiple risk factors
- **Actionable Recommendations**: Tailored retention strategies based on risk level

### 📈 Advanced Analytics
- **Churn Drivers**: Contract type, payment method, and tenure analysis
- **Segment Analysis**: Customer segmentation by payment method and contract
- **Trends Analysis**: Monthly charges distribution and churn patterns

### 📊 Data Explorer
- **Dataset Overview**: Shape, missing values, and data types
- **Raw Data Viewer**: Browse first 100 records
- **Statistical Summary**: Comprehensive descriptive statistics

## 🔧 Technical Details

### Technology Stack

**Frontend & Visualization:**
- Streamlit (Interactive web app)
- Plotly (Interactive charts)
- Matplotlib & Seaborn (Statistical plots)

**Machine Learning:**
- scikit-learn (ML algorithms)
- pandas (Data manipulation)
- numpy (Numerical computing)

**Data Processing:**
- pandas (Data analysis)
- openpyxl (Excel file handling)
- pickle (Model serialization)

### Data Pipeline

1. **Data Loading**: Excel file import with error handling
2. **Data Cleaning**: Missing value imputation, type conversion
3. **Feature Engineering**: Label encoding, feature selection
4. **Model Training**: Random Forest with balanced classes
5. **Model Evaluation**: Comprehensive performance metrics
6. **Deployment**: Streamlit dashboard with real-time predictions

### Risk Scoring Algorithm

```python
# Custom churn risk calculation
churn_score = 50  # Base score
if contract_type == "Month-to-month": churn_score += 20
if payment_method == "Electronic check": churn_score += 15
if internet_service == "Fiber optic": churn_score += 10
if tenure < 12: churn_score += 15
if monthly > 80: churn_score += 10
churn_score = min(churn_score, 100)  # Cap at 100
```

## 📊 Key Insights

### Churn Risk Factors
1. **Contract Type**: Month-to-month contracts show highest churn
2. **Tenure**: New customers (< 12 months) are at higher risk
3. **Payment Method**: Electronic check users churn more frequently
4. **Services**: Lack of additional services increases churn probability

### Business Recommendations

**High-Risk Customers (>70% churn probability):**
- 📞 Immediate personal outreach
- 💰 Offer 20-30% discount
- 📋 Upgrade to annual contract
- 🎁 Provide loyalty rewards

**Medium-Risk Customers (40-70% churn probability):**
- 📧 Targeted email campaigns
- 💳 Payment plan flexibility
- 📞 Proactive check-in calls

**Low-Risk Customers (<40% churn probability):**
- 😊 Maintain service quality
- 🎯 Cross-sell opportunities
- 📝 Collect improvement feedback

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions or support:
- Create an issue in the repository
- Contact the development team

---

**Built with ❤️ using Python, Streamlit, and Machine Learning**



