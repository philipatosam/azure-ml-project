
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import pickle
import numpy as np
import os

app = FastAPI(
    title="Churn Prediction API",
    description="Predicts customer churn probability for telecom customers",
    version="1.0.0"
)

# Load model and scaler
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "churn_model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)

class CustomerFeatures(BaseModel):
    features: List[List[float]]

class PredictionResponse(BaseModel):
    predictions: List[int]
    churn_probability: List[float]
    interpretation: List[str]

@app.get("/")
def root():
    return {
        "message": "Churn Prediction API is running",
        "model": "XGBoost with SMOTE",
        "version": "1.0.0"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionResponse)
def predict(data: CustomerFeatures):
    features = np.array(data.features)
    features_scaled = scaler.transform(features)
    predictions = model.predict(features_scaled).tolist()
    probabilities = model.predict_proba(features_scaled)[:, 1].tolist()
    interpretation = [
        "High churn risk" if p > 0.5 else "Low churn risk"
        for p in probabilities
    ]
    return {
        "predictions": predictions,
        "churn_probability": probabilities,
        "interpretation": interpretation
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
