
import json
import pickle
import numpy as np
import os

def init():
    global model, scaler
    model_path = os.path.join(os.environ.get("AZUREML_MODEL_DIR", ""), "churn_model.pkl")
    scaler_path = os.path.join(os.environ.get("AZUREML_MODEL_DIR", ""), "scaler.pkl")
    
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    print("Model and scaler loaded successfully!")

def run(raw_data):
    try:
        data = json.loads(raw_data)
        features = np.array(data["features"])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Get predictions and probabilities
        predictions = model.predict(features_scaled).tolist()
        probabilities = model.predict_proba(features_scaled)[:, 1].tolist()
        
        return {
            "predictions": predictions,
            "churn_probability": probabilities,
            "interpretation": [
                "High churn risk" if p > 0.5 else "Low churn risk" 
                for p in probabilities
            ]
        }
    except Exception as e:
        return {"error": str(e)}
