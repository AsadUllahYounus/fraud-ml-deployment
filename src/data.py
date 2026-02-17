from dataclasses import dataclass
import pandas as pd
from sklearn.datasets import make_classification

@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series

def generate_fraud_dataset(
    n_samples: int = 50000,
    n_features: int = 20,
    fraud_rate: float = 0.01,
    random_state: int = 42
) -> Dataset:
    """
    Synthetic fraud-like data: heavy class imbalance (fraud is rare).
    """
    if not (0 < fraud_rate < 0.5):
        raise ValueError("fraud_rate must be between 0 and 0.5")

    weights = [1 - fraud_rate, fraud_rate]

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=10,
        n_redundant=5,
        weights=weights,
        flip_y=0.01,
        class_sep=1.0,
        random_state=random_state,
    )

    feature_names = [f"f{i}" for i in range(n_features)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_s = pd.Series(y, name="is_fraud")
    return Dataset(X=X_df, y=y_s)

def validate_dataset(ds: Dataset) -> None:
    if ds.X.empty or ds.y.empty:
        raise ValueError("Dataset is empty")
    if ds.X.isnull().any().any():
        raise ValueError("X has missing values")
    if ds.y.isnull().any():
        raise ValueError("y has missing values")
    if set(ds.y.unique()) - {0, 1}:
        raise ValueError("y must be binary (0/1)")
