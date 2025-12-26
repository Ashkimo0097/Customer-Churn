import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

def plot_churn_distribution(df):
    """Plots the count of churn vs non-churn."""
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Churn', data=df, hue='Churn', palette='coolwarm', legend=False)
    plt.title('Churn Distribution')
    plt.xlabel('Churn (0 = No, 1 = Yes)')
    plt.ylabel('Count')
    plt.show()

def plot_interactions(df):
    """Plots interaction between Contract, PaymentMethod and Churn."""
    # Helper column for plotting
    df['ChurnBinary'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x='Contract', y='ChurnBinary', hue='PaymentMethod', data=df, errorbar=None)
    plt.title('Churn Rate by Contract and Payment Method')
    plt.ylabel('Churn Rate')
    plt.show()
    
    # Cleanup
    df.drop('ChurnBinary', axis=1, inplace=True)

def plot_metric_distributions(df):
    """Plots distributions for numerical metrics."""
    metrics = ['tenure', 'MonthlyCharges', 'TotalCharges']
    for metric in metrics:
        plt.figure(figsize=(14, 5))
        
        # Histogram
        plt.subplot(1, 2, 1)
        sns.histplot(data=df, x=metric, hue='Churn', kde=True, element="step", common_norm=False)
        plt.title(f'Distribution of {metric} by Churn')
        
        # Boxplot
        plt.subplot(1, 2, 2)
        sns.boxplot(x='Churn', y=metric, data=df)
        plt.title(f'{metric} Differences by Churn')
        plt.show()

def plot_confusion_matrix(cm, display_labels, title='Confusion Matrix'):
    """Plots the confusion matrix."""
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(cmap="coolwarm")
    plt.title(title)
    plt.show()

def plot_feature_importance(model, feature_names):
    """Plots the top 10 most important features or coefficients."""
    import pandas as pd
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        title = 'Top 10 Feature Importances'
    elif hasattr(model, 'coef_'):
        # For Logistic Regression, we look at the absolute value of coefficients
        importances = np.abs(model.coef_[0])
        title = 'Top 10 Feature Coefficients (Absolute)'
    else:
        print("Model does not provide feature importances or coefficients.")
        return

    indices = np.argsort(importances)[::-1]
    
    # Create DataFrame for easier plotting
    feature_importance_df = pd.DataFrame({
        'Feature': [feature_names[i] for i in indices],
        'Importance': importances[indices]
    })
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', hue='Feature', data=feature_importance_df.head(10), palette='viridis', legend=False)
    plt.title(title)
    plt.show()