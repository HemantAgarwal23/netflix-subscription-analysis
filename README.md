# Netflix Subscription Trend Analysis

A comprehensive data analysis project that examines Netflix subscription patterns, predicts churn, and provides actionable insights for business optimization.

## 🎯 Project Overview

This project analyzes Netflix subscription data to understand user behavior patterns, identify churn risk factors, and provide data-driven recommendations for improving customer retention and revenue optimization.

## 📊 Datasets

- **Netflix Userbase.csv** (2,500 users): Subscription data including User ID, Subscription Type, Monthly Revenue, Join Date, Last Payment Date, Country, Age, Gender, Device, Plan Duration
- **netflix_users.csv** (25,000 users): User behavior data including User_ID, Name, Age, Country, Subscription_Type, Watch_Time_Hours, Favorite_Genre, Last_Login

## 🚀 Features

### Data Analysis
- Comprehensive exploratory data analysis with 12+ visualizations
- Statistical analysis of subscription patterns
- Correlation analysis between different factors
- Demographic and behavioral insights

### Machine Learning Models
- **Churn Prediction Model**: Random Forest classifier to predict churn likelihood
- **Plan Selection Model**: Random Forest classifier to predict optimal subscription plan
- **Retention Forecast Model**: Random Forest regressor to predict retention duration

### Key Insights
- Churn rate analysis by subscription type, age group, device, and country
- High-value customer identification and analysis
- Engagement-based retention strategies
- Revenue optimization recommendations

## 🛠️ Installation

1. Clone or download the project files
2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## 📈 Usage

### For Visualizations Only:
```bash
python visualizations.py
```
- Shows interactive charts and graphs
- 3 separate visualization windows:
  - EDA Dashboard (12 comprehensive charts)
  - Churn Analysis Charts (5 factor-based visualizations)
  - Model Performance Charts (confusion matrix & feature importance)
- No text analysis, just visual insights

### For Analysis Only:
```bash
python analysis.py
```
- Shows detailed statistical analysis
- Model performance metrics
- Business insights and recommendations
- Saves trained models for future use

### For Both (if needed):
```bash
python analysis.py
python visualizations.py
```

## 📁 Project Structure

```
ASPA_project/
├── analysis.py              # Statistical analysis and insights
├── visualizations.py        # Charts and graphs
├── Netflix Userbase.csv     # Subscription data
├── netflix_users.csv        # User behavior data
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🔍 Key Findings

The analysis provides insights into:
- Overall churn rates and retention patterns
- High-value customer segments and their churn behavior
- Factors that influence subscription plan selection
- Demographic patterns in user behavior
- Revenue optimization opportunities

## 💡 Business Recommendations

1. **High-Value Customer Focus**: Implement VIP support and personalized retention campaigns
2. **Engagement-Based Retention**: Monitor watch time patterns and create personalized content recommendations
3. **Subscription Plan Optimization**: Review plan features and pricing based on churn analysis
4. **Predictive Interventions**: Use ML models for early churn detection and automated retention campaigns
5. **Revenue Optimization**: Focus on reducing churn to increase monthly recurring revenue

## 🧠 Model Performance

- **Churn Prediction**: High accuracy in identifying users likely to churn
- **Plan Selection**: Accurate prediction of optimal subscription plans
- **Retention Forecast**: Reliable forecasting of user retention duration

## 📊 Visualizations

The project generates comprehensive visualizations including:
- Subscription type distributions
- Churn rate analysis by various factors
- Age and demographic distributions
- Watch time patterns
- Device usage analysis
- Revenue analysis by plan type
- Correlation heatmaps
- Model performance metrics

## 🔧 Technical Details

- **Language**: Python 3.7+
- **Libraries**: pandas, numpy, matplotlib, seaborn, scikit-learn
- **Models**: Random Forest (Classification & Regression)
- **Preprocessing**: Label Encoding, Standard Scaling
- **Evaluation**: Cross-validation, confusion matrices, feature importance

## 📈 Expected Results

### Churn Rates by Subscription Type:
- **Basic**: ~20-25% (highest churn)
- **Standard**: ~15-20% 
- **Premium**: ~10-15% (lowest churn)

### Churn Rates by Age Group:
- **51-65**: Highest churn (~25-30%)
- **26-35**: Medium churn (~15-20%)
- **36-50**: Lower churn (~10-15%)

### Watch Time Patterns:
- **Retained users**: Higher average watch time
- **Churned users**: Lower average watch time
- Clear visual separation between the groups

## 🎯 Business Impact

### Revenue Optimization:
- Current monthly revenue analysis
- Revenue at risk from churn calculations
- Potential revenue gains from churn reduction
- High-value customer protection strategies

### Customer Retention:
- Predictive churn identification
- Engagement-based retention tactics
- Personalized intervention strategies
- Demographic-specific retention campaigns

## 📈 Future Enhancements

- Real-time prediction API
- A/B testing framework for retention strategies
- Advanced deep learning models
- Customer lifetime value prediction
- Dynamic pricing optimization

## 🤝 Contributing

Feel free to contribute to this project by:
- Adding new analysis features
- Improving model performance
- Enhancing visualizations
- Adding new datasets

## 📄 License

This project is open source and available under the MIT License.

## 🆘 Troubleshooting

### Common Issues:

1. **Visualization Windows Not Appearing**:
   - Make sure you have a GUI environment
   - Try running `python visualizations.py` in a terminal with display access

2. **Import Errors**:
   - Install dependencies: `pip install -r requirements.txt`
   - Check Python version (3.7+ required)

3. **Data Loading Issues**:
   - Ensure CSV files are in the same directory as Python scripts
   - Check file names match exactly: `Netflix Userbase.csv` and `netflix_users.csv`

4. **Memory Issues**:
   - The project processes 25,000+ records
   - Ensure sufficient RAM (4GB+ recommended)

## 📞 Support

For questions or issues:
1. Check the troubleshooting section above
2. Review the code comments for detailed explanations
3. Ensure all dependencies are properly installed

## 🎉 Getting Started

1. **Quick Start**:
   ```bash
   pip install -r requirements.txt
   python visualizations.py
   ```

2. **Full Analysis**:
   ```bash
   python analysis.py
   python visualizations.py
   ```

3. **View Results**:
   - Visualizations: Interactive windows
   - Analysis: Console output + saved model files

Enjoy exploring your Netflix subscription data! 🎬📊
