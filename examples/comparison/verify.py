"""Compare the exact split, estimator configuration and every prediction."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error


def verify(case):
    source = Path(__file__).parent
    direct = run_path(str(source / f"{case}_sklearn.py"))
    output = StringIO()
    with redirect_stdout(output):
        wrapped = run_path(str(source / f"{case}_bayaml.py"))
    ctx = wrapped["project"].context
    model = ctx.get_model()
    assert type(model) is type(direct["model"])
    assert model.get_params() == direct["model"].get_params()
    for name, table in zip(
        ("X_train", "X_test", "y_train", "y_test"), ctx.get_split_data()
    ):
        if isinstance(table, pd.Series):
            pd.testing.assert_series_equal(direct[name], table)
        else:
            pd.testing.assert_frame_equal(direct[name], table)
    expected = direct["predictions"]
    predictions = wrapped["predictions"]
    np.testing.assert_array_equal(expected, predictions)
    actual = direct["y_test"]
    print(f"{case.upper()}  |  {type(model).__name__}")
    print(f"Identical predictions: {len(predictions):,} / {len(actual):,}")
    if case == "flights":
        score = accuracy_score(actual, predictions)
        tn, fp, fn, tp = confusion_matrix(actual, predictions).ravel()
        print(f"Test accuracy: {score:.2%} ({tp + tn:,} correct)")
        print(f"Late arrivals: {tp:,} detected, {fn:,} missed")
        print(f"False alarms: {fp:,}")
    else:
        print(f"Mean absolute error: {mean_absolute_error(actual, predictions):.2f} MW")
    return direct, wrapped, output.getvalue()


if __name__ == "__main__":
    verify("flights")
    verify("power")
