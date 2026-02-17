from dataclasses import dataclass
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

@dataclass
class EvalResults:
    roc_auc: float
    pr_auc: float
    threshold: float
    precision: float
    recall: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int

def choose_threshold_for_recall(y_true: np.ndarray, y_proba: np.ndarray, target_recall: float = 0.80) -> float:
    """
    Choose a threshold that achieves at least target_recall.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

    # align thresholds with recalls[1:]
    recalls_t = recalls[1:]
    thresholds_t = thresholds

    idx = np.where(recalls_t >= target_recall)[0]
    if len(idx) == 0:
        return float(thresholds_t.min())
    return float(thresholds_t[idx[-1]])

def evaluate(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> EvalResults:
    roc_auc = float(roc_auc_score(y_true, y_proba))
    pr_auc = float(average_precision_score(y_true, y_proba))

    y_pred = (y_proba >= threshold).astype(int)

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return EvalResults(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        threshold=float(threshold),
        precision=precision,
        recall=recall,
        f1=f1,
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )
