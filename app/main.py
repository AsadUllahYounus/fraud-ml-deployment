from fastapi import FastAPI, Query
from app.schemas import FraudFeatures, ProbaResponse, PredictResponse
from src.predict import predict_proba_one, predict_one

app = FastAPI(title="Fraud Detection API", version="1.0.0")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict_proba", response_model=ProbaResponse)
def predict_proba(payload: FraudFeatures):
    proba = predict_proba_one(payload.model_dump())
    return ProbaResponse(probability=proba)

@app.post("/predict", response_model=PredictResponse)
def predict(
    payload: FraudFeatures,
    threshold: float | None = Query(
        default=None,
        ge=0,
        le=1,
        description="Override threshold. If not set, uses saved threshold from models/threshold.json."
    )
):
    out = predict_one(payload.model_dump(), threshold=threshold)
    return PredictResponse(**out)
