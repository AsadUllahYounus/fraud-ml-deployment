# Fraud Detection — End-to-End ML Deployment (FastAPI + CI)

A production-style machine learning project that trains an **imbalanced binary classifier** for fraud detection, selects an **operating threshold** to meet a target recall, saves artifacts, and deploys a **FastAPI** inference service.

This repo demonstrates ML Engineer skills: reproducible training, evaluation for imbalanced data, artifact management, API deployment, testing, and CI.

---

## Project Highlights

- **Imbalanced classification** (fraud is rare)
- Metrics designed for fraud:
  - **ROC-AUC**
  - **PR-AUC (Average Precision)**
  - Confusion matrix + precision/recall at a chosen threshold
- **Threshold selection** to achieve a **target recall** (business-driven)
- Artifacts saved:
  - `models/model.joblib`
  - `models/threshold.json`
  - `reports/metrics.json`
- **FastAPI** deployment:
  - `GET /health`
  - `POST /predict_proba`
  - `POST /predict` (uses saved threshold by default)
- **Unit tests** with `pytest`
- **GitHub Actions CI** runs training + tests on every push/PR

---

## Tech Stack

- Python, scikit-learn, pandas, numpy
- FastAPI + Uvicorn
- pytest
- GitHub Actions (CI)
- (Optional) Docker

---

## Quickstart (Local)

### 1) Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
