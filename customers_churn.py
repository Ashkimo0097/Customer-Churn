import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

dataset = pd.read_csv('Telco-Customer-Churn.csv')

dataset.head()

print(dataset.isnull().sum())
print(dataset.describe())

print(dataset['Churn'].value_counts())
sns.countplot(x='Churn', data=dataset, palette='coolwarm')
plt.title('Churn Distribution')
plt.xlabel('Churn (0 = No, 1 = Yes)')
plt.ylabel('Count')
plt.show()

dataset['TotalCharges'] = pd.to_numeric(dataset['TotalCharges'], errors='coerce')
dataset['TotalCharges'].fillna(dataset['TotalCharges'].median(), inplace=True)

# --- Feature Interactions & Distribution Analysis ---

# Create a binary Churn column for analysis (1 = Yes, 0 = No)
dataset['ChurnBinary'] = dataset['Churn'].map({'Yes': 1, 'No': 0})

print("\n--- Churn Rates by Contract Type x Payment Method ---")
# Group by Contract and PaymentMethod to see churn rates
interaction = dataset.groupby(['Contract', 'PaymentMethod'])['ChurnBinary'].mean().reset_index()
print(interaction.sort_values(by='ChurnBinary', ascending=False))

# Visualize the interaction
plt.figure(figsize=(12, 6))
sns.barplot(x='Contract', y='ChurnBinary', hue='PaymentMethod', data=dataset, errorbar=None)
plt.title('Churn Rate by Contract and Payment Method')
plt.ylabel('Churn Rate')
plt.show()

print("\n--- Distribution Differences for Churn vs Non-Churn ---")
# Metrics to examine
metrics = ['tenure', 'MonthlyCharges', 'TotalCharges']

for metric in metrics:
    plt.figure(figsize=(14, 5))
    
    # Histogram/KDE
    plt.subplot(1, 2, 1)
    sns.histplot(data=dataset, x=metric, hue='Churn', kde=True, element="step", common_norm=False)
    plt.title(f'Distribution of {metric} by Churn')
    
    # Boxplot
    plt.subplot(1, 2, 2)
    sns.boxplot(x='Churn', y=metric, data=dataset)
    plt.title(f'{metric} Differences by Churn')
    
    plt.show()

# Clean up temporary column
dataset.drop('ChurnBinary', axis=1, inplace=True)

# ----------------------------------------------------

labelencoder = LabelEncoder()
categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService',
                    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn']
for col in categorical_cols:
    dataset[col] = labelencoder.fit_transform(dataset[col])


X = dataset.drop(['customerID', 'Churn'], axis=1)
y = dataset['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

clf = RandomForestClassifier()
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")


cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
disp.plot(cmap="coolwarm")
plt.title('Confusion Matrix')
plt.show()