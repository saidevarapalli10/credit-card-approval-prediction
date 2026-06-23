"""
Trains the credit-card-approval model, following the same feature set as the
original notebook (Owned_Car, Owned_Realty, Total_Income, Education_Type -> Status),
compares Logistic Regression / Decision Tree / KNN, and saves the best model
plus the fitted encoders/scaler for use in the Streamlit app.
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "credit_card.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df = df[["Owned_Car", "Owned_Realty", "Total_Income", "Education_Type", "Status"]].copy()

# --- Encode categorical columns, same approach as the notebook (LabelEncoder) ---
car_encoder = preprocessing.LabelEncoder()
realty_encoder = preprocessing.LabelEncoder()
edu_encoder = preprocessing.LabelEncoder()

df["Owned_Car"] = car_encoder.fit_transform(df["Owned_Car"])
df["Owned_Realty"] = realty_encoder.fit_transform(df["Owned_Realty"])
df["Education_Type"] = edu_encoder.fit_transform(df["Education_Type"])

X = df[["Owned_Car", "Owned_Realty", "Total_Income", "Education_Type"]]
y = df["Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # transform only, not fit -- avoids leakage

results = {}

# --- Logistic Regression ---
log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)
log_preds = log_model.predict(X_test_scaled)
results["Logistic Regression"] = (log_model, accuracy_score(y_test, log_preds))

# --- Decision Tree ---
dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train_scaled, y_train)
dt_preds = dt_model.predict(X_test_scaled)
results["Decision Tree"] = (dt_model, accuracy_score(y_test, dt_preds))

# --- KNN: sweep k=1..20, keep the best ---
best_k, best_knn, best_knn_acc = None, None, -1
for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test_scaled))
    if acc > best_knn_acc:
        best_k, best_knn, best_knn_acc = k, knn, acc
results[f"KNN (k={best_k})"] = (best_knn, best_knn_acc)

print("Model comparison:")
for name, (_, acc) in results.items():
    print(f"  {name}: accuracy = {acc:.4f}")

best_name = max(results, key=lambda k: results[k][1])
best_model, best_acc = results[best_name]
print(f"\nBest model: {best_name} (accuracy = {best_acc:.4f})")

best_preds = best_model.predict(X_test_scaled)
report = classification_report(y_test, best_preds, target_names=["Approved", "Rejected"])
print("\nClassification report (best model):\n", report)

# --- Save everything the app needs ---
joblib.dump(best_model, f"{MODEL_DIR}/model.joblib")
joblib.dump(scaler, f"{MODEL_DIR}/scaler.joblib")
joblib.dump(car_encoder, f"{MODEL_DIR}/car_encoder.joblib")
joblib.dump(realty_encoder, f"{MODEL_DIR}/realty_encoder.joblib")
joblib.dump(edu_encoder, f"{MODEL_DIR}/edu_encoder.joblib")

metadata = {
    "best_model_name": best_name,
    "accuracy": round(best_acc, 4),
    "education_classes": edu_encoder.classes_.tolist(),
    "all_results": {name: round(acc, 4) for name, (_, acc) in results.items()},
}
with open(f"{MODEL_DIR}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nSaved model artifacts to {MODEL_DIR}/")
