from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import xgboost as xgb


def train_random_forest(x_train, y_train, **kwargs) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=kwargs.get("n_estimators", 200),
        max_depth=kwargs.get("max_depth", None),
        random_state=kwargs.get("random_state", 42),
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    return model


def train_xgboost(x_train, y_train, **kwargs) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(
        n_estimators=kwargs.get("n_estimators", 200),
        max_depth=kwargs.get("max_depth", 6),
        learning_rate=kwargs.get("learning_rate", 0.1),
        objective="multi:softprob",
        num_class=kwargs.get("num_class"),
        random_state=kwargs.get("random_state", 42),
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(x_train, y_train)
    return model


def evaluate_sklearn(model, x, y) -> tuple[dict[str, float], np.ndarray, float]:
    start = time.perf_counter()
    preds = model.predict(x)
    elapsed = time.perf_counter() - start
    metrics = {
        "accuracy": float(accuracy_score(y, preds)),
        "f1_macro": float(f1_score(y, preds, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, preds, average="weighted", zero_division=0)),
        "inference_seconds": elapsed,
        "samples": len(y),
    }
    return metrics, preds, elapsed
