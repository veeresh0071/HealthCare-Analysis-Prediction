import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path

# Read dataset
df = pd.read_csv("healthcare_dataset.csv")

# Standardize column names
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# Create model directory
os.makedirs("models", exist_ok=True)

# Data cleaning and preprocessing
df_clean = df.drop_duplicates()

# Select features for the model
features = ['age', 'gender', 'blood_type', 'admission_type', 'billing_amount', 'insurance_provider']
target = 'medical_condition'

# Prepare data
X = df_clean[features].copy()
y = df_clean[target].copy()

# Encode categorical variables
label_encoders = {}
categorical_cols = ['gender', 'blood_type', 'admission_type', 'insurance_provider']

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

# Encode target variable
le_target = LabelEncoder()
y = le_target.fit_transform(y)

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/healthcare_model.pkl")
print("Model trained and saved successfully!")
print(f"Model accuracy on test set: {model.score(X_test, y_test):.2f}")