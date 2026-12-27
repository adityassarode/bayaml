"""Aggregate the test predictions and verify them against direct scikit-learn runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from bayaml import Project


def compare(key, instruction, reference):
    project = Project("bikes.csv")
    plan = project.plan_workflow(instruction)
    Path(key + "-plan.json").write_text(json.dumps(
        [{"step": s.name, **s.params} for s in plan.steps], indent=2
    ))
    project.execute_workflow(plan)

    # Keep the row indices and verify that both implementations saw the same test set.
    train, test = train_test_split(pd.read_csv("bikes.csv"), test_size=0.2, random_state=42)
    reference.fit(train.drop(columns="rentals"), train.rentals)
    direct = reference.predict(test.drop(columns="rentals"))
    data = project.context.get_X_test().copy()
    np.testing.assert_array_equal(data.index, test.index)
    predictions = project.context.get_predictions()
    np.testing.assert_allclose(predictions, direct)

    data["actual"] = project.context.get_y_test()
    data["predicted"] = predictions
    data["month"] = data.yr * 12 + data.mnth
    data.index.name = "record"
    data.to_csv(key + "-test.csv")
    grouped = data.groupby(["month", "hr"]).agg(
        mean=("predicted", "mean"), count=("predicted", "size"), actual=("actual", "mean")
    ).reset_index()
    grouped.to_csv(key + "-means.csv", index=False)
    print(key, "matched on", len(data), "test hours.")
    print("Largest monthly mean by hour of day")
    print(grouped.nlargest(1, "mean").to_string(index=False))


if __name__ == "__main__":
    compare("forest", "Estimate rentals with a random forest", RandomForestRegressor(random_state=42))
    compare("linear", "Estimate rentals with linear regression", LinearRegression())
