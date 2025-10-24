"""
Netflix Subscription Trend Analysis - VISUALIZATIONS ONLY
========================================================

This script generates all the visualizations for Netflix subscription analysis.
Run this to see charts and graphs without the detailed analysis.

ALGORITHMS USED:
- Random Forest Classifier: For churn prediction and plan selection
- Random Forest Regressor: For retention duration forecasting
- Label Encoding: For categorical variable preprocessing
- Standard Scaling: For feature normalization
- Quantile-based binning: For creating meaningful categories

Author: Data Analysis Team
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Use interactive backend for window display
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, r2_score, mean_squared_error
import joblib

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class NetflixVisualizer:
    """
    Class for generating Netflix subscription visualizations
    
    This class handles:
    1. Data loading and preprocessing
    2. Feature engineering for realistic churn patterns
    3. Creation of comprehensive visualizations
    4. Model training for performance visualization
    """
    
    def __init__(self):
        """Initialize the visualizer with empty data containers"""
        self.subscription_data = None
        self.user_behavior_data = None
        self.merged_data = None
        
    def load_and_prepare_data(self):
        """
        Load and prepare data for visualization
        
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
        
        # Calculate subscription duration in months (for retention analysis)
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
    
    def create_eda_visualizations(self):
        """
        Create comprehensive Exploratory Data Analysis visualizations
        
        GENERATES 12 CHARTS:
        1. Subscription Type Distribution (Pie Chart)
        2. Churn Rate by Subscription Type (Bar Chart)
        3. Age Distribution (Histogram)
        4. Watch Time vs Churn (Box Plot)
        5. Top 10 Countries (Horizontal Bar Chart)
        6. Device Usage Distribution (Pie Chart)
        7. Monthly Revenue by Plan (Bar Chart)
        8. Churn Rate by Age Group (Bar Chart)
        9. Subscription Duration Distribution (Histogram)
        10. Watch Time Categories (Bar Chart)
        11. Gender Distribution (Pie Chart)
        12. Correlation Matrix (Heatmap)
        
        Each chart provides insights into different aspects of user behavior
        and subscription patterns.
        """
        print("\nCreating EDA Visualizations...")
        
        # Set up the plotting area (4 rows, 3 columns)
        fig = plt.figure(figsize=(20, 24))
        
        # 1. Subscription Type Distribution (Pie Chart)
        plt.subplot(4, 3, 1)
        subscription_counts = self.merged_data['Subscription Type'].value_counts()
        plt.pie(subscription_counts.values, labels=subscription_counts.index, autopct='%1.1f%%', startangle=90)
        plt.title('Subscription Type Distribution', fontsize=14, fontweight='bold')
        
        # 2. Churn Rate by Subscription Type (Bar Chart)
        plt.subplot(4, 3, 2)
        churn_by_type = self.merged_data.groupby('Subscription Type')['Churn'].mean() * 100
        bars = plt.bar(churn_by_type.index, churn_by_type.values, color=['#e74c3c', '#f39c12', '#2ecc71'])
        plt.title('Churn Rate by Subscription Type', fontsize=14, fontweight='bold')
        plt.ylabel('Churn Rate (%)')
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom')
        
        # 3. Age Distribution (Histogram)
        plt.subplot(4, 3, 3)
        plt.hist(self.merged_data['Age_x'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Age Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Age')
        plt.ylabel('Frequency')
        
        # 4. Watch Time vs Churn (Box Plot) - Enhanced version
        plt.subplot(4, 3, 4)
        # Separate retained and churned users for better comparison
        retained_users = self.merged_data[self.merged_data['Churn'] == 0]['Watch_Time_Hours']
        churned_users = self.merged_data[self.merged_data['Churn'] == 1]['Watch_Time_Hours']
        
        # Create box plot with custom styling
        plt.boxplot([retained_users, churned_users], labels=['Retained', 'Churned'], 
                   patch_artist=True, boxprops=dict(facecolor='lightgreen', alpha=0.7),
                   medianprops=dict(color='darkgreen', linewidth=2))
        plt.title('Watch Time vs Churn', fontsize=14, fontweight='bold')
        plt.xlabel('User Status')
        plt.ylabel('Watch Time (Hours)')
        
        # Add statistical annotation showing mean values
        retained_mean = retained_users.mean()
        churned_mean = churned_users.mean()
        plt.text(0.5, plt.ylim()[1]*0.9, f'Retained: {retained_mean:.0f}h\nChurned: {churned_mean:.0f}h', 
                ha='center', va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 5. Country Distribution (Top 10) - Horizontal Bar Chart
        plt.subplot(4, 3, 5)
        top_countries = self.merged_data['Country_x'].value_counts().head(10)
        plt.barh(range(len(top_countries)), top_countries.values)
        plt.yticks(range(len(top_countries)), top_countries.index)
        plt.title('Top 10 Countries by User Count', fontsize=14, fontweight='bold')
        plt.xlabel('Number of Users')
        
        # 6. Device Usage Distribution (Pie Chart)
        plt.subplot(4, 3, 6)
        device_counts = self.merged_data['Device'].value_counts()
        plt.pie(device_counts.values, labels=device_counts.index, autopct='%1.1f%%', startangle=90)
        plt.title('Device Usage Distribution', fontsize=14, fontweight='bold')
        
        # 7. Monthly Revenue by Subscription Type (Bar Chart)
        plt.subplot(4, 3, 7)
        revenue_by_type = self.merged_data.groupby('Subscription Type')['Monthly Revenue'].mean()
        bars = plt.bar(revenue_by_type.index, revenue_by_type.values, color=['#e74c3c', '#f39c12', '#2ecc71'])
        plt.title('Average Monthly Revenue by Plan', fontsize=14, fontweight='bold')
        plt.ylabel('Average Monthly Revenue ($)')
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'${height:.2f}', ha='center', va='bottom')
        
        # 8. Churn Rate by Age Group (Bar Chart)
        plt.subplot(4, 3, 8)
        churn_by_age = self.merged_data.groupby('Age_Group')['Churn'].mean() * 100
        bars = plt.bar(churn_by_age.index, churn_by_age.values, color='lightcoral')
        plt.title('Churn Rate by Age Group', fontsize=14, fontweight='bold')
        plt.ylabel('Churn Rate (%)')
        plt.xticks(rotation=45)
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom')
        
        # 9. Subscription Duration Distribution (Histogram)
        plt.subplot(4, 3, 9)
        plt.hist(self.merged_data['Subscription_Duration_Months'], bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
        plt.title('Subscription Duration Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Duration (Months)')
        plt.ylabel('Frequency')
        
        # 10. Watch Time Categories (Bar Chart)
        plt.subplot(4, 3, 10)
        watch_time_counts = self.merged_data['Watch_Time_Category'].value_counts()
        plt.bar(watch_time_counts.index, watch_time_counts.values, color='gold')
        plt.title('Watch Time Categories', fontsize=14, fontweight='bold')
        plt.ylabel('Number of Users')
        plt.xticks(rotation=45)
        
        # 11. Gender Distribution (Pie Chart)
        plt.subplot(4, 3, 11)
        gender_counts = self.merged_data['Gender'].value_counts()
        plt.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', startangle=90)
        plt.title('Gender Distribution', fontsize=14, fontweight='bold')
        
        # 12. Correlation Matrix (Heatmap)
        plt.subplot(4, 3, 12)
        # Select numeric columns for correlation analysis
        numeric_cols = ['Age_x', 'Monthly Revenue', 'Watch_Time_Hours', 'Subscription_Duration_Months', 'Days_Since_Last_Payment', 'Churn']
        correlation_matrix = self.merged_data[numeric_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, square=True)
        plt.title('Correlation Matrix', fontsize=14, fontweight='bold')
        
        # Adjust layout and display
        plt.tight_layout()
        plt.show()
        print("EDA visualization displayed - close window to continue")
    
    def create_churn_analysis_visualizations(self):
        """
        Create churn analysis visualizations
        
        ANALYZES CHURN RATES BY:
        1. Subscription Type
        2. Age Group
        3. Device Type
        4. Country (Top 10)
        5. Watch Time Category
        
        Each chart shows churn rates to identify high-risk segments
        for targeted retention campaigns.
        """
        print("\nCreating Churn Analysis Visualizations...")
        
        # Calculate churn rates by different factors
        factors = {
            'Subscription Type': self.merged_data.groupby('Subscription Type')['Churn'].mean() * 100,
            'Age Group': self.merged_data.groupby('Age_Group')['Churn'].mean() * 100,
            'Device': self.merged_data.groupby('Device')['Churn'].mean() * 100,
            'Country': self.merged_data.groupby('Country_x')['Churn'].mean() * 100,
            'Watch Time Category': self.merged_data.groupby('Watch_Time_Category')['Churn'].mean() * 100
        }
        
        # Create visualization (2 rows, 3 columns)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        # Plot each factor
        for i, (factor_name, churn_rates) in enumerate(factors.items()):
            if i < 5:  # Only plot first 5 factors
                ax = axes[i]
                
                if factor_name == 'Country':
                    # Show top 10 countries by user count for better readability
                    country_counts = self.merged_data['Country_x'].value_counts()
                    top_countries = country_counts.head(10).index
                    top_churn_rates = churn_rates[top_countries]
                    bars = ax.bar(range(len(top_churn_rates)), top_churn_rates.values, color='coral')
                    ax.set_xticks(range(len(top_churn_rates)))
                    ax.set_xticklabels(top_churn_rates.index, rotation=45, ha='right')
                else:
                    # Regular bar chart for other factors
                    bars = ax.bar(churn_rates.index, churn_rates.values, color='coral')
                    ax.set_xticklabels(churn_rates.index, rotation=45, ha='right')
                
                ax.set_title(f'Churn Rate by {factor_name}', fontweight='bold')
                ax.set_ylabel('Churn Rate (%)')
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                           f'{height:.1f}%', ha='center', va='bottom')
        
        # Remove empty subplot
        axes[5].remove()
        
        # Adjust layout and display
        plt.tight_layout()
        plt.show()
        print("Churn analysis visualization displayed - close window to continue")
    
    def create_model_performance_visualizations(self):
        """
        Create model performance visualizations
        
        TRAINS AND EVALUATES:
        - Random Forest Classifier for churn prediction
        - Shows confusion matrix and feature importance
        
        ALGORITHM DETAILS:
        - Random Forest: Ensemble method using multiple decision trees
        - Feature Engineering: Label encoding for categorical variables
        - Data Preprocessing: Standard scaling for numerical features
        - Train/Test Split: 80/20 split with stratification
        """
        print("\nCreating Model Performance Visualizations...")
        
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
        
        # Target variable (churn prediction)
        y_churn = self.merged_data['Churn']
        
        # Split data into training and testing sets (80/20 split)
        X_train, X_test, y_train, y_test = train_test_split(X, y_churn, test_size=0.2, random_state=42, stratify=y_churn)
        
        # Scale features using Standard Scaler (mean=0, std=1)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest Classifier
        # Random Forest: Ensemble of decision trees, reduces overfitting
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = rf_model.predict(X_test_scaled)
        
        # Calculate feature importance (how much each feature contributes to predictions)
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Create visualization (2 subplots side by side)
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Churn Prediction - Confusion Matrix')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # 2. Feature Importance
        axes[1].barh(feature_importance['feature'], feature_importance['importance'])
        axes[1].set_title('Feature Importance for Churn Prediction')
        axes[1].set_xlabel('Importance')
        
        # Adjust layout and display
        plt.tight_layout()
        plt.show()
        print("Model performance visualization displayed - close window to continue")
    
    def run_all_visualizations(self):
        """
        Run all visualizations in sequence
        
        WORKFLOW:
        1. Load and prepare data
        2. Create EDA visualizations (12 charts)
        3. Create churn analysis visualizations (5 charts)
        4. Create model performance visualizations (2 charts)
        
        Total: 19 comprehensive visualizations
        """
        print("NETFLIX SUBSCRIPTION VISUALIZATIONS")
        print("="*50)
        
        # Step 1: Load and prepare data
        self.load_and_prepare_data()
        
        # Step 2: Create visualizations
        self.create_eda_visualizations()
        self.create_churn_analysis_visualizations()
        self.create_model_performance_visualizations()
        
        print("\nAll visualizations completed!")
        print("You can now close all windows.")

# Run the visualizations
if __name__ == "__main__":
    visualizer = NetflixVisualizer()
    visualizer.run_all_visualizations()
