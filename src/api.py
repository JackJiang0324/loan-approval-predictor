from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os
from typing import Dict, Any

app = FastAPI(title="Loan Approval Inference")
MODEL_PATH = os.environ.get("MODEL_PATH", "outputs/model.joblib")

class InputData(BaseModel):
    features: Dict[str, Any]

# load model at startup
try:
    saved = joblib.load(MODEL_PATH)
    if isinstance(saved, dict) and "model" in saved and "feature_names" in saved:
        model = saved["model"]
        FEATURE_NAMES = saved["feature_names"]
    else:
        model = saved
        FEATURE_NAMES = None
except Exception as e:
    model = None
    print(f"[API] failed to load model at {MODEL_PATH}: {e}")

@app.post("/predict")
def predict(data: InputData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not available")
    # Convert input dict to DataFrame-like 1-row structure
    import pandas as pd
    if FEATURE_NAMES is not None:
        input_lower = {k.lower(): v for k, v in data.features.items()}
        row = {}
        for k in FEATURE_NAMES:
            if k is None:
                row[k] = None
                continue
            if k.lower() in ("loan_id", "loanid", "id", "loan_status", "approved"):
                row[k] = None
                continue
            row[k] = input_lower.get(k.lower(), None)
        X = pd.DataFrame([row])
    else:
        X = pd.DataFrame([data.features])
    try:
        proba = model.predict_proba(X)[:, 1].tolist()
        pred = model.predict(X).tolist()
    except Exception:
        # Some unsupervised models may not have predict_proba
        pred = model.predict(X).tolist()
        proba = [None for _ in pred]
    return {"prediction": pred[0], "probability": proba[0]}
