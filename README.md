# Customer-Churn-Analysis-Prediction
An end-to-end data science project that analyzes customer behavior and predicts churn using the Telco Customer Churn dataset. The project includes data cleaning, feature engineering, exploratory data analysis, models comparison (Random Forest &amp; Logistic Regression), performance evaluation, feature importance analysis, and model saving.


### Customer Churn Analysis & Prediction

This project implements a **complete machine learning pipeline** to analyze and predict customer churn in a telecom business using the **Telco Customer Churn dataset**.

The goal is twofold:

1. **Predict customer churn** using supervised machine learning models
2. **Extract meaningful business insights** that explain churn behavior and support retention strategies

### Key Features

### 1. Data Cleaning & Preprocessing

- Converts `TotalCharges` to numeric and handles missing values
- Encodes categorical variables
- Scales numerical features for model training

### 2. Feature Engineering

- **Tenure grouping** (customer lifecycle segmentation)
- **Average charges per tenure** to normalize customer spending behavior
- **Streaming service bundling indicator** to capture service usage patterns

### 3. Exploratory Data Analysis (EDA)

- Churn distribution analysis
- Churn rate comparison across **contract types and payment methods**
- Distribution and boxplot comparisons for:
    - Tenure
    - Monthly charges
    - Total charges

### 4. Machine Learning Models

- **Random Forest Classifier**
- **Logistic Regression**

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

### 5. Model Interpretability

- Feature importance (Random Forest)
- Coefficient analysis (Logistic Regression)
- Visual explanations of model decisions

### 6. Model Persistence

- Trained models are saved using `joblib` for future deployment or inference

### Business Impact

This project goes beyond prediction by identifying **key drivers of churn**, such as:

- Contract duration
- Payment methods
- Tenure length
- Monthly and total charges
- Value-added service adoption

These insights can help telecom companies:

- Design targeted retention campaigns
- Improve contract and pricing strategies
- Identify high-risk customers early

### Tech Stack

- **Python**
- **Pandas & NumPy** – Data processing
- **Seaborn & Matplotlib** – Data visualization
- **Scikit-learn** – Machine learning & evaluation
- **Joblib** – Model persistence

## Dataset
This project uses the **Telco Customer Churn Dataset**.
You can download it [here](https://media.geeksforgeeks.org/wp-content/uploads/20250324112511187444/Telco-Customer-Churn.csv)
