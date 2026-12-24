"""Score the shipped model on the held-out test split and print its metrics."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "data" / "Lead Scoring.csv"
MODEL_PATH = ROOT / "models" / "lead_scoring_model.pkl"
THRESHOLD_PATH = ROOT / "models" / "optimal_threshold.pkl"
TARGET = "Converted"


def load_test_split() -> tuple[pd.DataFrame, pd.Series]:
    """Recreate the stratified 20% test split used in the notebook."""
    df = pd.read_csv(DATA_PATH)
    _, X_test, _, y_test = train_test_split(
        df.drop(columns=[TARGET]),
        df[TARGET],
        test_size=0.20,
        random_state=42,
        stratify=df[TARGET],
    )
    return X_test, y_test


def capture_at(y_true: np.ndarray, scores: np.ndarray, share: float) -> float:
    """Return the share of conversions found in the top-scoring share of leads."""
    order = np.argsort(-scores)
    top = order[: int(len(scores) * share)]
    return float(y_true[top].sum() / y_true.sum())


def effort_for(y_true: np.ndarray, scores: np.ndarray, target: float) -> float:
    """Return the share of leads to call to reach a target share of conversions."""
    found = np.cumsum(y_true[np.argsort(-scores)]) / y_true.sum()
    return float((np.searchsorted(found, target) + 1) / len(scores))


def evaluate() -> dict[str, float]:
    """Return the test-set metrics of the shipped model."""
    model = joblib.load(MODEL_PATH)
    threshold = joblib.load(THRESHOLD_PATH)
    X_test, y_test = load_test_split()
    y_true = y_test.to_numpy()
    scores = model.predict_proba(X_test)[:, 1]
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "f1": f1_score(y_true, scores >= threshold),
        "capture_at_30": capture_at(y_true, scores, 0.30),
        "effort_for_80": effort_for(y_true, scores, 0.80),
    }


if __name__ == "__main__":
    for name, value in evaluate().items():
        print(f"{name:15} {value:.4f}")
