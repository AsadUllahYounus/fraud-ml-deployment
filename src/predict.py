from pathlib import Path
import json
import joblib
import pandas as pd

MODEL_PATH = Path("models/model.joblib")
THRESHOLD_PATH = Path("models/threshold.json")

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train first: python -m src.train")
    return joblib.load(MODEL_PATH)

def load_threshold(default: float = 0.5) -> float:
    if not THRESHOLD_PATH.exists():
        return default
    with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return float(obj.get("threshold", default))

def predict_proba_one(features: dict) -> float:
    model = load_model()
    df = pd.DataFrame([features])
    proba = model.predict_proba(df)[0, 1]
    return float(proba)

def predict_one(features: dict, threshold: float | None = None) -> dict:
    proba = predict_proba_one(features)
    th = load_threshold() if threshold is None else float(threshold)
    pred = int(proba >= th)
    return {"is_fraud": pred, "probability": proba, "threshold": th}

