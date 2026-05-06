
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import pickle
import os

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument("--data_path", type=str, help="Path to training data")
parser.add_argument("--model_output", type=str, help="Path to save model")
args = parser.parse_args()

# Load data
print("Loading data...")
df = pd.read_csv(args.data_path)

# Preprocessing
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"])
df = df.drop(columns=["customerID"])
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Encode categoricals
cat_cols = df.select_dtypes(include="object").columns.tolist()
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Split features and target
X = df_encoded.drop(columns=["Churn"])
y = df_encoded["Churn"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Apply SMOTE
print("Applying SMOTE...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)

# Train model
print("Training XGBoost model...")
model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42
)
model.fit(X_train_scaled, y_train_resampled)

# Evaluate
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
roc_auc = roc_auc_score(y_test, y_pred_proba)

print(f"ROC AUC Score: {roc_auc:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Save model and scaler
os.makedirs(args.model_output, exist_ok=True)
with open(os.path.join(args.model_output, "churn_model.pkl"), "wb") as f:
    pickle.dump(model, f)
with open(os.path.join(args.model_output, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

print("Model and scaler saved successfully!")
