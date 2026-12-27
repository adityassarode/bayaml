"""Check Bayaml against the same threshold search written in scikit-learn."""

import numpy as np
from direct import fit_direct
from prepare import load_split

from bayaml import Project


def main():
    train, test = load_split()
    model, cutoff = fit_direct(train)
    rule = Project(train).tune_threshold(
        "Classify failure with a random forest",
        miss_cost=500,
        false_alarm_cost=10,
        model_params={"n_jobs": 3},
    )
    X_test = test.drop(columns="failure")
    assert cutoff == rule.threshold
    np.testing.assert_array_equal(model.predict(X_test), rule.estimator.predict(X_test))
    np.testing.assert_array_equal(
        model.predict_proba(X_test)[:, 1] >= cutoff,
        rule.predict(X_test),
    )
    print(f"Both implementations chose {cutoff:.2%}.")
    print(f"All {len(test):,} test decisions match.")
    print(rule.evaluate(test))
    revised = rule.with_costs(miss_cost=100, false_alarm_cost=10)
    assert revised.estimator is rule.estimator
    print(f"Revised threshold at 10:1, without refitting: {revised.threshold:.2%}")
    rule.curve.to_csv("validation.csv", index=False)


if __name__ == "__main__":
    main()
