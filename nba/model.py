"""Churn model with an out-of-time test."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .features import FEATURES, HORIZON


@dataclass
class Evaluation:
    base_rate: float
    average_precision: float
    baseline_average_precision: float
    lift_top_decile: float
    mean_predicted: float
    n_test: int


def temporal_split(df: pd.DataFrame, test_months: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test on the latest labeled months. A gap of HORIZON months keeps every
    training label resolved before the first test snapshot."""
    known = df[df["label_known"]]
    first_test = known["month"].max() - test_months + 1
    train = known[known["month"] + HORIZON < first_test]
    test = known[known["month"] >= first_test]
    return train, test


def train(df: pd.DataFrame, seed: int = 7) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=seed, n_jobs=2, verbose=-1,
    )
    return model.fit(df[FEATURES], df["label"])


def lift_at(y: np.ndarray, score: np.ndarray, share: float = 0.10) -> float:
    k = max(1, int(len(y) * share))
    top = np.argsort(-score, kind="stable")[:k]
    return float(y[top].mean() / y.mean())


def evaluate(model: lgb.LGBMClassifier, test: pd.DataFrame) -> Evaluation:
    y = test["label"].to_numpy()
    p = model.predict_proba(test[FEATURES])[:, 1]
    # The rule a team would use without a model: usage is falling.
    baseline = -test["logins_change_3m"].to_numpy()
    return Evaluation(
        base_rate=float(y.mean()),
        average_precision=float(average_precision_score(y, p)),
        baseline_average_precision=float(average_precision_score(y, baseline)),
        lift_top_decile=lift_at(y, p),
        mean_predicted=float(p.mean()),
        n_test=len(y),
    )
