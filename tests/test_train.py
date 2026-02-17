from pathlib import Path
from src.train import train_and_save

def test_training_creates_artifacts():
    metrics = train_and_save(n_samples=5000, fraud_rate=0.02, target_recall=0.8)
    assert "roc_auc" in metrics
    assert Path("models/model.joblib").exists()
    assert Path("models/threshold.json").exists()
    assert Path("reports/metrics.json").exists()

