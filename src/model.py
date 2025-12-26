import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score

def preprocess_features(df):
    """Encodes categorical features and prepares X, y."""
    labelencoder = LabelEncoder()
    # Updated list to include new feature 'tenure_group'
    categorical_cols = [
        'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService',
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn', 'tenure_group'
    ]
    
    # Avoid modifying original dataframe
    df_processed = df.copy()
    
    for col in categorical_cols:
        # Check if column exists (in case feature engineering wasn't run or column missing)
        if col in df_processed.columns:
            df_processed[col] = labelencoder.fit_transform(df_processed[col])
        
    X = df_processed.drop(['customerID', 'Churn'], axis=1)
    y = df_processed['Churn']
    
    return X, y

def train_and_evaluate(X, y):
    """Splits data, scales features, trains multiple models, and evaluates."""
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    models = {
        'RandomForest': RandomForestClassifier(random_state=0),
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=0)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Calculate probabilities for ROC-AUC
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = None

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else "N/A"
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'cm': cm,
            'model': model
        }
        
    return results, X_test # Return X_test if needed later, or just results

def save_model(model, filepath='model.pkl'):
    """Saves the trained model to disk."""
    import joblib
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")