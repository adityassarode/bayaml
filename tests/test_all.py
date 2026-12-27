"""Exercise every evaluation format without network access or collection side effects."""

import numpy as np
import pandas as pd
import pytest

from bayaml import Project


@pytest.mark.parametrize(
    "mode",
    [
        "dict",
        "original",
        "pretty",
        "full",
        "sklearn",
        "table",
        "pandas",
        "numpy",
        "json",
        "markdown",
        "latex",
        "diagnostic",
    ],
)
@pytest.mark.parametrize(
    "task, model, metric",
    [
        ("regression", "linear_regression", "r2"),
        ("classification", "logistic_regression", "accuracy"),
    ],
)
def test_evaluation_formats(tmp_path, mode, task, model, metric):
    x = np.arange(30)
    data = pd.DataFrame({"y": x % 2 if task == "classification" else 2 * x, "x": x})
    manual = Project(data, target="y", workspace=tmp_path)
    manual.split.train_test()
    manual.model.create(model)
    manual.model.train()
    output = getattr(manual.evaluate, task)(mode=mode)
    metrics = manual.context.get_metrics()
    assert metric in metrics
    if mode == "pandas":
        assert metric in output["Metric"].values
    elif mode == "numpy":
        assert output.ndim == 1 and metrics[metric] in output
    else:
        assert output == metrics

    auto = Project(data.assign(group=x % 3), target="y", workspace=tmp_path)
    instruction = (
        f"train {task} model using {model.replace('_', ' ')} evaluate model {mode}"
    )
    plan = auto.auto(instruction, preview=True)
    assert [s.params["mode"] for s in plan.steps if s.name == "evaluate"] == [mode]
    auto.auto(instruction)
    assert auto.context.get_target() == "y"
    assert metric in auto.context.get_metrics()
