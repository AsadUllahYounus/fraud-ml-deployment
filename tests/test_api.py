from fastapi.testclient import TestClient
from app.main import app
from src.train import train_and_save

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict_endpoints():
    # Ensure artifacts exist for prediction
    train_and_save(n_samples=5000, fraud_rate=0.02, target_recall=0.8)

    payload = {f"f{i}": 0.1 * ((-1) ** i) for i in range(20)}

    r1 = client.post("/predict_proba", json=payload)
    assert r1.status_code == 200
    assert 0 <= r1.json()["probability"] <= 1

    r2 = client.post("/predict", json=payload)
    assert r2.status_code == 200
    out = r2.json()
    assert out["is_fraud"] in [0, 1]
    assert 0 <= out["probability"] <= 1
    assert 0 <= out["threshold"] <= 1
