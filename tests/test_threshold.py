import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from bayaml import Project
from bayaml.threshold import _cost_curve


@pytest.fixture
def train():
    return pd.DataFrame(
        {
            "x": [1, 9, 2, 8, 4, 6, 7, 0, 8, np.nan, 3, 4],
            "failure": [0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1],
        }
    )


def test_policy_matches_brute_force(train):
    p = Project(train)
    rule = p.tune_threshold(
        "Classify failure with logistic regression",
        miss_cost=3,
        false_alarm_cost=1,
        folds=3,
    )
    y = train.failure
    scores = cross_val_predict(
        make_pipeline(
            SimpleImputer(strategy="median"), LogisticRegression(random_state=42)
        ),
        train[["x"]],
        y,
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        method="predict_proba",
    )[:, 1]
    choices = [np.inf, *sorted(set(scores), reverse=True)]
    costs = [
        3 * ((scores < t) & (y == 1)).sum() + ((scores >= t) & (y == 0)).sum()
        for t in choices
    ]
    np.testing.assert_array_equal(rule.curve.cost, costs)
    assert rule.threshold == choices[np.argmin(costs)]
    assert not p.context.is_split
    assert p.context.get_target() is None


def test_reprice_without_refitting_and_positive_first(train):
    train["failure"] = train.failure.map({1: "broken", 0: "ok"})
    model = DummyClassifier(strategy="prior")
    rule = Project(train, target="failure").tune_threshold(
        estimator=model,
        positive_label="broken",
        folds=3,
        miss_cost=1,
        false_alarm_cost=3,
    )
    other = rule.with_costs(miss_cost=3, false_alarm_cost=1)
    assert rule.estimator is other.estimator
    assert not hasattr(model, "classes_")
    assert rule.threshold == np.inf
    assert other.threshold == 0.5
    assert other.curve is not rule.curve
    test = pd.DataFrame({"x": [1, 2, 3], "failure": ["broken", "ok", "broken"]})
    assert list(rule.predict(test[["x"]])) == ["ok"] * 3
    assert list(other.predict(test[["x"]])) == ["broken"] * 3
    metrics = other.evaluate(test).loc["tuned"]
    assert metrics.cost == 1
    assert metrics.false_alarms == 1
    assert metrics.misses == 0
    assert metrics.accuracy == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="known"):
        rule.evaluate(test.assign(failure="unknown"))


def test_ties_grouped_and_inclusive():
    curve = _cost_curve(
        np.array([True, False, True, False]), np.array([0.1, 0.1, 0.8, 0.3]), 2, 1
    )
    assert list(curve.cost) == [4, 2, 3, 2]
    assert curve.loc[curve.cost.idxmin(), "threshold"] == 0.8


@pytest.mark.parametrize(
    "fp,fn", [(0, 0), (1, -1), (np.inf, 1), (1, np.nan), (True, 1)]
)
def test_invalid_costs(train, fp, fn):
    with pytest.raises(ValueError, match="Costs"):
        Project(train).tune_threshold(
            "Classify failure with RF", miss_cost=fn, false_alarm_cost=fp
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"positive_label": "unknown"},
        {"folds": 7},
        {"folds": 1},
        {"instruction": "Estimate failure with random forest"},
        {"instruction": "Classify failure with RF, hold out 20%"},
        {"instruction": "Classify missing with RF"},
        {"instruction": "Classify failure with SVM"},
        {"estimator": LogisticRegression()},
    ],
)
def test_reject_ambiguous_requests(train, kwargs):
    args = dict(instruction="Classify failure with RF", miss_cost=5, false_alarm_cost=1)
    with pytest.raises(ValueError):
        Project(train).tune_threshold(**{**args, **kwargs})


def test_random_forest_and_split_guard(train):
    project = Project(train, target="failure")
    policy = project.tune_threshold(
        "Classify failure with a random forest",
        miss_cost=5,
        false_alarm_cost=1,
        model_params={"n_estimators": 4},
        folds=2,
    )
    assert policy.estimator[-1].n_estimators == 4
    project.split.train_test()
    with pytest.raises(RuntimeError, match="training rows"):
        project.tune_threshold(
            "Classify failure with RF", miss_cost=5, false_alarm_cost=1
        )
