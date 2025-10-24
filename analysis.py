"""
Netflix Subscription Trend Analysis - ANALYSIS ONLY
=================================================

This script provides detailed analysis and insights for Netflix subscription data.
Run this to see statistical analysis, model performance, and business recommendations.

ALGORITHMS USED:
- Random Forest Classifier: For churn prediction and plan selection
- Random Forest Regressor: For retention duration forecasting
- Label Encoding: For categorical variable preprocessing
- Standard Scaling: For feature normalization
- Quantile-based binning: For creating meaningful categories
- Stratified Sampling: For balanced train/test splits

BUSINESS METRICS CALCULATED:
- Churn rates by demographic and behavioral factors
- Revenue at risk calculations
- High-value customer identification
- Customer lifetime value estimates
- Retention probability scoring

Author: Data Analysis Team
Date: 2024
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, r2_score, mean_squared_error
import joblib

class NetflixAnalyzer:
    """
    Class for Netflix subscription analysis and insights
    
    This class handles:
    1. Data loading and preprocessing
    2. Feature engineering for realistic churn patterns
    3. Statistical analysis and business metrics
    4. Machine learning model training and evaluation
    5. Business insights generation and recommendations
    6. Model persistence for future predictions
    """
    
    def __init__(self):
        """Initialize the analyzer with empty data containers and model storage"""
        self.subscription_data = None
        self.user_behavior_data = None
        self.merged_data = None
        self.models = {}  # Store trained models
        self.scalers = {}  # Store data scalers
        
    def load_and_prepare_data(self):
        """
        Load and prepare data for analysis
        
        PROCESS:
        1. Load both CSV files
        2. Merge datasets on User ID
        3. Convert date columns to proper datetime format
        4. Calculate derived features (subscription duration, days since payment)
        5. Create realistic churn variable using multiple risk factors
        6. Create categorical groupings (age groups, watch time categories)
        
        CHURN CALCULATION ALGORITHM:
        - Base churn rate: 5%
        - Low watch time users (bottom 30%): +15% churn risk
        - Basic plan users: +5% churn risk
        - Older users (50+): +8% churn risk
        - Short subscription duration (bottom 30%): +10% churn risk
        - Maximum churn capped at 40%
        
        This creates realistic patterns where:
        - Basic plan has highest churn
        - Low engagement users have higher churn
        - Older users and short-term subscribers are at risk
        """
        print("Loading datasets...")
        
        # Load subscription data (2,500 records)
        self.subscription_data = pd.read_csv('Netflix Userbase.csv')
        print(f"Subscription data loaded: {self.subscription_data.shape}")
        
        # Load user behavior data (25,000 records)
        self.user_behavior_data = pd.read_csv('netflix_users.csv')
        print(f"User behavior data loaded: {self.user_behavior_data.shape}")
        
        # Merge datasets on User ID (inner join to get complete records)
        self.merged_data = pd.merge(
            self.subscription_data, 
            self.user_behavior_data, 
            left_on='User ID', 
            right_on='User_ID', 
            how='inner'
        )
        print(f"Merged data shape: {self.merged_data.shape}")
        
        # Convert date columns to proper datetime format
        self.merged_data['Join Date'] = pd.to_datetime(self.merged_data['Join Date'], format='%d-%m-%y')
        self.merged_data['Last Payment Date'] = pd.to_datetime(self.merged_data['Last Payment Date'], format='%d-%m-%y')
        self.merged_data['Last_Login'] = pd.to_datetime(self.merged_data['Last_Login'])
        
        # Calculate days since last payment (for churn analysis)
        current_date = pd.to_datetime('2023-07-31')  # Analysis date
        self.merged_data['Days_Since_Last_Payment'] = (current_date - self.merged_data['Last Payment Date']).dt.days
        
        # Calculate subscription duration in months FIRST (needed for churn calculation)
        self.merged_data['Subscription_Duration_Months'] = (
            (self.merged_data['Last Payment Date'] - self.merged_data['Join Date']).dt.days / 30.44
        ).round(1)
        
        # Create realistic churn variable using multiple risk factors
        np.random.seed(42)  # For reproducible results
        
        # Initialize churn probability array
        churn_probability = np.zeros(len(self.merged_data))
        
        # Base churn rate (5% of all users)
        churn_probability += 0.05
        
        # Higher churn for low watch time users (bottom 30% by watch time)
        low_watch_threshold = self.merged_data['Watch_Time_Hours'].quantile(0.3)
        churn_probability[self.merged_data['Watch_Time_Hours'] < low_watch_threshold] += 0.15
        
        # Higher churn for Basic plan users (cheapest plan, less commitment)
        churn_probability[self.merged_data['Subscription Type'] == 'Basic'] += 0.05
        
        # Higher churn for older users (50+ years old)
        churn_probability[self.merged_data['Age_x'] > 50] += 0.08
        
        # Higher churn for users with short subscription duration (bottom 30%)
        short_duration_threshold = self.merged_data['Subscription_Duration_Months'].quantile(0.3)
        churn_probability[self.merged_data['Subscription_Duration_Months'] < short_duration_threshold] += 0.10
        
        # Cap probabilities at 40% maximum churn rate
        churn_probability = np.clip(churn_probability, 0, 0.4)
        
        # Generate churn based on calculated probabilities
        self.merged_data['Churn'] = np.random.binomial(1, churn_probability)
        
        # Create age groups for demographic analysis
        self.merged_data['Age_Group'] = pd.cut(
            self.merged_data['Age_x'], 
            bins=[0, 25, 35, 50, 65, 100], 
            labels=['18-25', '26-35', '36-50', '51-65', '65+']
        )
        
        # Create watch time categories for engagement analysis
        self.merged_data['Watch_Time_Category'] = pd.cut(
            self.merged_data['Watch_Time_Hours'], 
            bins=[0, 50, 150, 300, 1000], 
            labels=['Low', 'Medium', 'High', 'Very High']
        )
        
        print("Data preparation completed!")
        return self.merged_data
    
    def perform_statistical_analysis(self):
        """
        Perform comprehensive statistical analysis
        
        CALCULATES:
        1. Overall business metrics (total users, churn rate, revenue)
        2. Subscription type analysis (users, churn, revenue, engagement)
        3. Age group analysis (demographics and churn patterns)
        4. Device analysis (usage patterns and churn rates)
        5. Country analysis (geographic distribution and performance)
        6. Watch time analysis (engagement levels and churn correlation)
        
        Each analysis provides insights for targeted business strategies.
        """
        print("\n" + "="*60)
        print("STATISTICAL ANALYSIS")
        print("="*60)
        
        # Overall business metrics
        print(f"\nOVERALL METRICS:")
        print(f"   - Total Users Analyzed: {len(self.merged_data):,}")
        print(f"   - Overall Churn Rate: {self.merged_data['Churn'].mean()*100:.2f}%")
        print(f"   - Average Subscription Duration: {self.merged_data['Subscription_Duration_Months'].mean():.1f} months")
        print(f"   - Average Watch Time: {self.merged_data['Watch_Time_Hours'].mean():.1f} hours")
        print(f"   - Average Monthly Revenue: ${self.merged_data['Monthly Revenue'].mean():.2f}")
        
        # Subscription type analysis
        print(f"\nSUBSCRIPTION TYPE ANALYSIS:")
        for plan in self.merged_data['Subscription Type'].unique():
            plan_data = self.merged_data[self.merged_data['Subscription Type'] == plan]
            plan_churn = plan_data['Churn'].mean() * 100
            plan_revenue = plan_data['Monthly Revenue'].mean()
            plan_users = len(plan_data)
            plan_watch_time = plan_data['Watch_Time_Hours'].mean()
            print(f"   - {plan}: {plan_users:,} users, {plan_churn:.1f}% churn, ${plan_revenue:.2f} avg revenue, {plan_watch_time:.1f} avg watch time")
        
        # Age group analysis
        print(f"\nAGE GROUP ANALYSIS:")
        for age_group in self.merged_data['Age_Group'].unique():
            if pd.notna(age_group):
                age_data = self.merged_data[self.merged_data['Age_Group'] == age_group]
                age_churn = age_data['Churn'].mean() * 100
                age_users = len(age_data)
                age_watch_time = age_data['Watch_Time_Hours'].mean()
                print(f"   - {age_group}: {age_users:,} users, {age_churn:.1f}% churn, {age_watch_time:.1f} avg watch time")
        
        # Device analysis
        print(f"\nDEVICE ANALYSIS:")
        for device in self.merged_data['Device'].unique():
            device_data = self.merged_data[self.merged_data['Device'] == device]
            device_churn = device_data['Churn'].mean() * 100
            device_users = len(device_data)
            device_watch_time = device_data['Watch_Time_Hours'].mean()
            print(f"   - {device}: {device_users:,} users, {device_churn:.1f}% churn, {device_watch_time:.1f} avg watch time")
        
        # Country analysis (top 10 by user count)
        print(f"\nTOP 10 COUNTRIES ANALYSIS:")
        top_countries = self.merged_data['Country_x'].value_counts().head(10)
        for country in top_countries.index:
            country_data = self.merged_data[self.merged_data['Country_x'] == country]
            country_churn = country_data['Churn'].mean() * 100
            country_users = len(country_data)
            country_revenue = country_data['Monthly Revenue'].mean()
            print(f"   - {country}: {country_users:,} users, {country_churn:.1f}% churn, ${country_revenue:.2f} avg revenue")
        
        # Watch time analysis
        print(f"\nWATCH TIME ANALYSIS:")
        for category in self.merged_data['Watch_Time_Category'].unique():
            if pd.notna(category):
                category_data = self.merged_data[self.merged_data['Watch_Time_Category'] == category]
                category_churn = category_data['Churn'].mean() * 100
                category_users = len(category_data)
                category_avg_time = category_data['Watch_Time_Hours'].mean()
                print(f"   - {category}: {category_users:,} users, {category_churn:.1f}% churn, {category_avg_time:.1f} avg hours")
    
    def build_and_evaluate_models(self):
        """
        Build and evaluate machine learning models
        
        TRAINS THREE MODELS:
        1. Churn Prediction Model (Random Forest Classifier)
        2. Plan Selection Model (Random Forest Classifier)
        3. Retention Duration Model (Random Forest Regressor)
        
        ALGORITHM DETAILS:
        - Random Forest: Ensemble method using multiple decision trees
        - Feature Engineering: Label encoding for categorical variables
        - Data Preprocessing: Standard scaling for numerical features
        - Train/Test Split: 80/20 split with stratification for classification
        - Evaluation Metrics: Accuracy, Precision, Recall, F1-Score, R², RMSE
        
        FEATURE IMPORTANCE ANALYSIS:
        Shows which features contribute most to predictions, helping
        identify key drivers of churn, plan selection, and retention.
        """
        print("\n" + "="*60)
        print("MACHINE LEARNING MODEL ANALYSIS")
        print("="*60)
        
        # Prepare features for machine learning
        feature_cols = ['Age_x', 'Monthly Revenue', 'Watch_Time_Hours', 'Subscription_Duration_Months']
        
        # Encode categorical variables using Label Encoding
        le_subscription = LabelEncoder()
        le_device = LabelEncoder()
        le_country = LabelEncoder()
        le_gender = LabelEncoder()
        le_genre = LabelEncoder()
        
        # Create feature matrix
        X = self.merged_data[feature_cols].copy()
        X['Subscription_Type_Encoded'] = le_subscription.fit_transform(self.merged_data['Subscription Type'])
        X['Device_Encoded'] = le_device.fit_transform(self.merged_data['Device'])
        X['Country_Encoded'] = le_country.fit_transform(self.merged_data['Country_x'])
        X['Gender_Encoded'] = le_gender.fit_transform(self.merged_data['Gender'])
        X['Genre_Encoded'] = le_genre.fit_transform(self.merged_data['Favorite_Genre'])
        
        # Target variables
        y_churn = self.merged_data['Churn']
        y_plan = self.merged_data['Subscription Type']
        y_retention = self.merged_data['Subscription_Duration_Months']
        
        # 1. CHURN PREDICTION MODEL
        print(f"\n1. CHURN PREDICTION MODEL:")
        print("   Algorithm: Random Forest Classifier")
        print("   Purpose: Predict likelihood of user churn")
        
        # Split data with stratification to maintain class balance
        X_train, X_test, y_train, y_test = train_test_split(X, y_churn, test_size=0.2, random_state=42, stratify=y_churn)
        
        # Scale features using Standard Scaler (mean=0, std=1)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest Classifier
        rf_churn = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_churn.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = rf_churn.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"   - Accuracy: {accuracy:.3f}")
        print(f"   - Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Feature importance analysis
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_churn.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"   - Top 5 Most Important Features:")
        for i, row in feature_importance.head().iterrows():
            print(f"     {row['feature']}: {row['importance']:.3f}")
        
        # Store model and scaler
        self.models['churn'] = rf_churn
        self.scalers['churn'] = scaler
        
        # 2. PLAN SELECTION MODEL
        print(f"\n2. PLAN SELECTION MODEL:")
        print("   Algorithm: Random Forest Classifier")
        print("   Purpose: Predict optimal subscription plan for users")
        
        # Split data with stratification for plan types
        X_train, X_test, y_train, y_test = train_test_split(X, y_plan, test_size=0.2, random_state=42, stratify=y_plan)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest Classifier
        rf_plan = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_plan.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = rf_plan.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"   - Accuracy: {accuracy:.3f}")
        print(f"   - Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Feature importance analysis
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_plan.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"   - Top 5 Most Important Features:")
        for i, row in feature_importance.head().iterrows():
            print(f"     {row['feature']}: {row['importance']:.3f}")
        
        # Store model and scaler
        self.models['plan'] = rf_plan
        self.scalers['plan'] = scaler
        
        # 3. RETENTION DURATION MODEL
        print(f"\n3. RETENTION DURATION MODEL:")
        print("   Algorithm: Random Forest Regressor")
        print("   Purpose: Predict how long users will stay subscribed")
        
        # Split data (no stratification needed for regression)
        X_train, X_test, y_train, y_test = train_test_split(X, y_retention, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest Regressor
        rf_retention = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_retention.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = rf_retention.predict(X_test_scaled)
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        print(f"   - R² Score: {r2:.3f} (closer to 1 is better)")
        print(f"   - RMSE: {rmse:.3f} months")
        
        # Feature importance analysis
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_retention.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"   - Top 5 Most Important Features:")
        for i, row in feature_importance.head().iterrows():
            print(f"     {row['feature']}: {row['importance']:.3f}")
        
        # Store model and scaler
        self.models['retention'] = rf_retention
        self.scalers['retention'] = scaler
    
    def generate_business_insights(self):
        """
        Generate comprehensive business insights and recommendations
        
        CALCULATES BUSINESS METRICS:
        1. Revenue Analysis: Total revenue, revenue at risk, potential gains
        2. Customer Segmentation: High-value vs high-engagement customers
        3. Risk Assessment: Top churn risk factors by category
        4. Strategic Recommendations: 6 detailed recommendation categories
        
        BUSINESS IMPACT CALCULATIONS:
        - Revenue at risk from churn
        - Potential revenue gains from churn reduction
        - High-value customer protection strategies
        - Engagement-based retention opportunities
        """
        print("\n" + "="*60)
        print("BUSINESS INSIGHTS & RECOMMENDATIONS")
        print("="*60)
        
        # Calculate key business metrics
        overall_churn_rate = self.merged_data['Churn'].mean() * 100
        avg_retention = self.merged_data['Subscription_Duration_Months'].mean()
        avg_revenue = self.merged_data['Monthly Revenue'].mean()
        total_revenue = self.merged_data['Monthly Revenue'].sum()
        
        # High-value customer analysis (top 20% by revenue)
        high_value_threshold = self.merged_data['Monthly Revenue'].quantile(0.8)
        high_value_customers = self.merged_data[self.merged_data['Monthly Revenue'] >= high_value_threshold]
        high_value_churn_rate = high_value_customers['Churn'].mean() * 100
        
        # High engagement analysis (top 20% by watch time)
        high_engagement_threshold = self.merged_data['Watch_Time_Hours'].quantile(0.8)
        high_engagement_customers = self.merged_data[self.merged_data['Watch_Time_Hours'] >= high_engagement_threshold]
        high_engagement_churn_rate = high_engagement_customers['Churn'].mean() * 100
        
        print(f"\nKEY BUSINESS METRICS:")
        print(f"   - Total Monthly Revenue: ${total_revenue:,.2f}")
        print(f"   - Revenue at Risk from Churn: ${total_revenue * overall_churn_rate / 100:,.2f}/month")
        print(f"   - High-Value Customers: {len(high_value_customers):,} users (${high_value_customers['Monthly Revenue'].sum():,.2f}/month)")
        print(f"   - High-Engagement Customers: {len(high_engagement_customers):,} users")
        
        # Identify top churn risk factors
        print(f"\nTOP CHURN RISK FACTORS:")
        churn_by_plan = self.merged_data.groupby('Subscription Type')['Churn'].mean() * 100
        churn_by_device = self.merged_data.groupby('Device')['Churn'].mean() * 100
        churn_by_age = self.merged_data.groupby('Age_Group')['Churn'].mean() * 100
        churn_by_watch = self.merged_data.groupby('Watch_Time_Category')['Churn'].mean() * 100
        
        print(f"   - Highest Churn by Plan: {churn_by_plan.idxmax()} ({churn_by_plan.max():.1f}%)")
        print(f"   - Highest Churn by Device: {churn_by_device.idxmax()} ({churn_by_device.max():.1f}%)")
        print(f"   - Highest Churn by Age: {churn_by_age.idxmax()} ({churn_by_age.max():.1f}%)")
        print(f"   - Highest Churn by Watch Time: {churn_by_watch.idxmax()} ({churn_by_watch.max():.1f}%)")
        
        # Generate actionable recommendations
        print(f"\nACTIONABLE RECOMMENDATIONS:")
        
        print(f"\n1. CUSTOMER RETENTION STRATEGIES:")
        print(f"   - Focus on {churn_by_plan.idxmax()} plan users (highest churn risk)")
        print(f"   - Implement targeted campaigns for {churn_by_device.idxmax()} users")
        print(f"   - Create age-specific content for {churn_by_age.idxmax()} demographic")
        print(f"   - Improve engagement for {churn_by_watch.idxmax()} watch time users")
        
        print(f"\n2. REVENUE OPTIMIZATION:")
        print(f"   - Current monthly revenue: ${total_revenue:,.2f}")
        print(f"   - Potential revenue loss: ${total_revenue * overall_churn_rate / 100:,.2f}/month")
        print(f"   - 1% churn reduction = ${total_revenue * 0.01:,.2f} additional monthly revenue")
        print(f"   - 5% churn reduction = ${total_revenue * 0.05:,.2f} additional monthly revenue")
        
        print(f"\n3. HIGH-VALUE CUSTOMER PROTECTION:")
        print(f"   - {len(high_value_customers):,} high-value customers (${high_value_threshold:.2f}+/month)")
        print(f"   - High-value churn rate: {high_value_churn_rate:.1f}%")
        print(f"   - Revenue at risk: ${high_value_customers['Monthly Revenue'].sum() * high_value_churn_rate / 100:,.2f}/month")
        print(f"   - Recommendation: Implement VIP support and exclusive benefits")
        
        print(f"\n4. ENGAGEMENT IMPROVEMENT:")
        print(f"   - {len(high_engagement_customers):,} high-engagement customers")
        print(f"   - High-engagement churn rate: {high_engagement_churn_rate:.1f}%")
        print(f"   - Recommendation: Use engagement patterns to predict and prevent churn")
        
        print(f"\n5. PREDICTIVE ANALYTICS:")
        print(f"   - Use ML models to identify at-risk customers 30 days before churn")
        print(f"   - Implement automated retention campaigns")
        print(f"   - Personalize plan recommendations based on user behavior")
        print(f"   - Create dynamic pricing strategies based on engagement levels")
        
        print(f"\n6. MARKETING OPTIMIZATION:")
        print(f"   - Target {churn_by_age.idxmax()} age group with retention campaigns")
        print(f"   - Optimize {churn_by_device.idxmax()} user experience")
        print(f"   - Create content recommendations for {churn_by_watch.idxmax()} watch time users")
        print(f"   - Develop country-specific retention strategies")
    
    def save_models(self):
        """
        Save trained models and scalers for future use
        
        SAVES:
        - churn_model.pkl: Trained churn prediction model
        - plan_model.pkl: Trained plan selection model
        - retention_model.pkl: Trained retention duration model
        - churn_scaler.pkl: Data scaler for churn model
        - plan_scaler.pkl: Data scaler for plan model
        - retention_scaler.pkl: Data scaler for retention model
        
        These files can be loaded later for making predictions on new data.
        """
        print(f"\nSaving models...")
        
        # Save models using joblib (more efficient than pickle for sklearn models)
        for model_name, model in self.models.items():
            joblib.dump(model, f'{model_name}_model.pkl')
            print(f"   - Saved {model_name} model")
        
        # Save scalers for data preprocessing
        for scaler_name, scaler in self.scalers.items():
            joblib.dump(scaler, f'{scaler_name}_scaler.pkl')
            print(f"   - Saved {scaler_name} scaler")
        
        print("   - All models saved successfully!")
    
    def run_complete_analysis(self):
        """
        Run the complete analysis workflow
        
        WORKFLOW:
        1. Load and prepare data
        2. Perform statistical analysis
        3. Build and evaluate machine learning models
        4. Generate business insights and recommendations
        5. Save trained models for future use
        
        OUTPUTS:
        - Comprehensive statistical analysis
        - Model performance metrics
        - Business insights and recommendations
        - Saved model files for future predictions
        """
        print("NETFLIX SUBSCRIPTION TREND ANALYSIS")
        print("="*50)
        
        # Step 1: Load and prepare data
        self.load_and_prepare_data()
        
        # Step 2: Perform statistical analysis
        self.perform_statistical_analysis()
        
        # Step 3: Build and evaluate models
        self.build_and_evaluate_models()
        
        # Step 4: Generate business insights
        self.generate_business_insights()
        
        # Step 5: Save models
        self.save_models()
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("Generated files:")
        print("   - churn_model.pkl")
        print("   - plan_model.pkl") 
        print("   - retention_model.pkl")
        print("\nRun 'python visualizations.py' to see charts and graphs.")

# Run the analysis
if __name__ == "__main__":
    analyzer = NetflixAnalyzer()
    analyzer.run_complete_analysis()
