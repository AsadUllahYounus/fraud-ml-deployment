from pathlib import Path
import json
import joblib
from sklearn.model_selection import train_test_split

from src.data import generate_fraud_dataset, validate_dataset
from src.features import build_model
from src.utils import choose_threshold_for_recall, evaluate

ARTIFACT_DIR = Path("models")
REPORT_DIR = Path("reports")

def train_and_save(
    n_samples: int = 50000,
    fraud_rate: float = 0.01,
    target_recall: float = 0.80,
) -> dict:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    ds = generate_fraud_dataset(n_samples=n_samples, fraud_rate=fraud_rate)
    validate_dataset(ds)

    X_train, X_test, y_train, y_test = train_test_split(
        ds.X, ds.y,
        test_size=0.2,
        random_state=42,
        stratify=ds.y
    )

    model = build_model()
    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]

    threshold = choose_threshold_for_recall(y_test.to_numpy(), y_proba, target_recall=target_recall)
    results = evaluate(y_test.to_numpy(), y_proba, threshold)

    joblib.dump(model, ARTIFACT_DIR / "model.joblib")

    metrics = {
        "roc_auc": results.roc_auc,
        "pr_auc": results.pr_auc,
        "threshold": results.threshold,
        "precision_at_threshold": results.precision,
        "recall_at_threshold": results.recall,
        "f1_at_threshold": results.f1,
        "confusion_matrix": {"tn": results.tn, "fp": results.fp, "fn": results.fn, "tp": results.tp},
        "n_samples": int(n_samples),
        "fraud_rate": float(fraud_rate),
        "target_recall": float(target_recall),
    }

    with open(REPORT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(ARTIFACT_DIR / "threshold.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": results.threshold}, f, indent=2)

    return metrics

if __name__ == "__main__":
    m = train_and_save()
    print("Training complete.")
    print(json.dumps(m, indent=2))
