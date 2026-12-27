"""Select a binary decision threshold using only out-of-fold training scores."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.utils.multiclass import unique_labels

from .instructions import parse_training
from .registry import get_model


def _validate_costs(miss_cost: float, false_alarm_cost: float) -> None:
    costs = (miss_cost, false_alarm_cost)
    if any(
        isinstance(c, bool) or not isinstance(c, Real) or not np.isfinite(c) or c < 0
        for c in costs
    ) or not any(costs):
        raise ValueError("Costs must be finite, nonnegative and not both zero.")


def _cost_curve(y, scores, miss_cost, false_alarm_cost):
    """Sweep all distinct scores together, keeping ties on the same side."""
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected finite probabilities in [0, 1].")
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    # A consistent 'never flag' candidate across scikit-learn versions.
    thresholds[0] = np.inf
    misses = np.rint((1 - tpr) * y.sum()).astype(int)
    alarms = np.rint(fpr * (~y).sum()).astype(int)
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "misses": misses,
            "false_alarms": alarms,
            "cost": misses * miss_cost + alarms * false_alarm_cost,
        }
    )


@dataclass(frozen=True)
class ThresholdPolicy:
    """A fitted classifier and a decision rule. The curve uses training rows only."""

    estimator: Any
    target: str
    positive_label: Any
    threshold: float
    miss_cost: float
    false_alarm_cost: float
    curve: pd.DataFrame

    def with_costs(
        self, *, miss_cost: float, false_alarm_cost: float
    ) -> ThresholdPolicy:
        """Return a new rule from saved fold counts without fitting another model."""
        _validate_costs(miss_cost, false_alarm_cost)
        curve = self.curve.copy()
        curve["cost"] = curve.misses * float(miss_cost) + curve.false_alarms * float(
            false_alarm_cost
        )
        return replace(
            self,
            curve=curve,
            threshold=float(curve.loc[curve.cost.idxmin(), "threshold"]),
            miss_cost=float(miss_cost),
            false_alarm_cost=float(false_alarm_cost),
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict original class labels from features without the target column."""
        labels = self.estimator.classes_
        pos = int(labels[1] == self.positive_label)
        scores = self.estimator.predict_proba(X)[:, pos]
        return np.where(scores >= self.threshold, labels[pos], labels[1 - pos])

    def evaluate(self, test: pd.DataFrame) -> pd.DataFrame:
        """Compare native and tuned decisions on the same labeled holdout."""
        if test.empty or not test.columns.is_unique or self.target not in test:
            raise ValueError("Expected a nonempty test table with a target column.")
        y = test[self.target]
        if not y.isin(self.estimator.classes_).all():
            raise ValueError("Test labels must be known, nonmissing classes.")
        actual = (y == self.positive_label).to_numpy(dtype=bool)
        X = test.drop(columns=self.target)
        rows = {}
        for name, pred in (
            ("default", self.estimator.predict(X)),
            ("tuned", self.predict(X)),
        ):
            flag = pred == self.positive_label
            misses = int((actual & ~flag).sum())
            alarms = int((~actual & flag).sum())
            rows[name] = {
                "accuracy": float((actual == flag).mean()),
                "misses": misses,
                "false_alarms": alarms,
                "cost": misses * self.miss_cost + alarms * self.false_alarm_cost,
            }
        return pd.DataFrame.from_dict(rows, orient="index")


def fit_policy(
    train: pd.DataFrame,
    target: str | None,
    seed: int,
    instruction: str | None,
    estimator: Any,
    model_params: Mapping[str, Any] | None,
    positive_label: Any,
    miss_cost: float,
    false_alarm_cost: float,
    folds: int,
) -> ThresholdPolicy:
    if not train.columns.is_unique:
        raise ValueError("Duplicate column names are ambiguous.")
    _validate_costs(miss_cost, false_alarm_cost)
    if (instruction is None) == (estimator is None):
        raise ValueError("Supply either a classification instruction or an estimator.")
    if instruction is not None:
        spec = parse_training(instruction)
        if spec["test_size"] is not None or spec["task"] == "regression":
            raise ValueError("Use a classification instruction without a holdout.")
        if target and spec["target"] and target != spec["target"]:
            raise ValueError("Instruction and project targets disagree.")
        target = spec["target"] or target
        if spec["seed"] is not None:
            seed = spec["seed"]
        name = spec["model_name"]
        if name not in {"random_forest", "logistic_regression"}:
            raise ValueError("Specify a random forest or logistic regression.")
        if name == "random_forest":
            name += "_classifier"
        options = {"random_state": seed, **(model_params or {})}
        estimator = make_pipeline(
            SimpleImputer(strategy="median"), get_model(name)(**options)
        )
    else:
        if model_params:
            raise ValueError("Configure a custom estimator directly.")
        estimator = clone(estimator)
    if not is_classifier(estimator) or not hasattr(estimator, "predict_proba"):
        raise ValueError("Supply a classifier with predict_proba.")
    if target is None or target not in train or len(train.columns) < 2:
        raise ValueError("Supply a valid target and at least one feature.")
    X, y = train.drop(columns=target), train[target]
    if y.isna().any() or y.nunique() != 2 or not y.isin([positive_label]).any():
        raise ValueError("Expected two nonmissing classes including positive_label.")
    if (
        isinstance(folds, bool)
        or not isinstance(folds, Integral)
        or folds < 2
        or min((y == positive_label).sum(), (y != positive_label).sum()) < folds
    ):
        raise ValueError(
            "Use at least two folds and at least one of each class per fold."
        )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    pos = int(unique_labels(y)[1] == positive_label)
    scores = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba")[:, pos]
    curve = _cost_curve(
        (y == positive_label).to_numpy(dtype=bool),
        scores.astype(float),
        float(miss_cost),
        float(false_alarm_cost),
    )
    # roc_curve orders thresholds from high to low. Break cost ties conservatively.
    threshold = float(curve.loc[curve.cost.idxmin(), "threshold"])
    estimator.fit(X, y)
    return ThresholdPolicy(
        estimator,
        target,
        positive_label,
        threshold,
        float(miss_cost),
        float(false_alarm_cost),
        curve,
    )
