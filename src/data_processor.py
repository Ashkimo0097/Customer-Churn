import pandas as pd
import numpy as np

def load_data(filepath):
    """Loads the CSV dataset."""
    return pd.read_csv(filepath)

def clean_data(df):
    """Performs initial data cleaning."""
    # Convert TotalCharges to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Fill missing values
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    
    return df

def feature_engineering(df):
    """Creates new features to improve model performance."""
    # 1. Tenure Grouping
    # Bin tenure into 12-month groups (0-12, 13-24, 25-36, 37-48, 49-60, 60+)
    bins = [0, 12, 24, 36, 48, 60, np.inf]
    labels = ['0-12', '13-24', '25-36', '37-48', '49-60', '60+']
    df['tenure_group'] = pd.cut(df['tenure'], bins=bins, labels=labels, right=False)
    
    # 2. Charges per Tenure (Average monthly charge over their lifetime)
    # Add 1 to tenure to avoid division by zero
    df['charges_per_tenure'] = df['TotalCharges'] / (df['tenure'] + 1)
    
    # 3. Streaming Both Services
    # Flag if customer has both StreamingTV and StreamingMovies
    df['streaming_both'] = ((df['StreamingTV'] == 'Yes') & (df['StreamingMovies'] == 'Yes')).astype(int)
    
    return df