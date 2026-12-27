import pandas as pd
import pytest

from bayaml import Project, compare_models


@pytest.fixture
def data():
    return pd.DataFrame({"x": range(40), "sale price": [i * 3.0 for i in range(40)]})


def test_plan_controls_and_model(data):
    project = Project(data)
    plan = project.plan_workflow(
        'Estimate "sale price" with a random forest, hold out 25%, seed 7, report as json',
        model_params={"n_estimators": 8},
    )
    assert not project.context.is_split
    assert plan.model_name == "random_forest_regressor"
    result = project.execute_workflow(plan)
    assert "r2" in result["metrics"]
    assert project.context.get_model().n_estimators == 8
    assert project.context.get_seed() == 7
    assert len(project.context.get_y_test()) == 10


def test_overrides_and_changes(data):
    project = Project(data)
    plan = project.plan_workflow(
        "fit linear regression, 80/20 split", seed=0, test_size=0.3
    )
    split = next(step for step in plan.steps if step.name == "split")
    assert split.params == {"seed": 0, "test_size": 0.3}
    split.params["seed"] = 9
    with pytest.raises(ValueError, match="changed"):
        project.execute_workflow(plan)


@pytest.mark.parametrize(
    "text",
    [
        "classify x using linear regression",
        "train with svm and random forest",
        "fit a model and don't deploy model",
        "train hold out 120%",
        "hello",
        "train with XGBoost",
        "train 90/40 split",
    ],
)
def test_reject_ambiguous_instructions(text, data):
    with pytest.raises(ValueError):
        Project(data).plan_workflow(text)


def test_csv_and_aliases(data):
    data.to_csv("input data.csv", index=False)
    project = Project()
    result = project.auto(
        'use "input data.csv" predict "sale price" using RF, 75/25 split'
    )
    assert result["model_used"] == "random_forest_regressor"
    assert len(project.context.get_y_test()) == 10


def test_named_api(data, tmp_path):
    p = Project(data, target="sale price")
    assert p.train_and_evaluate("linear_regression")["r2"] == pytest.approx(1)
    result = compare_models(
        data, "sale price", models=["linear_regression"], workspace=tmp_path
    )
    assert result["best_model"] == "linear_regression"
    assert (tmp_path / "leaderboard.json").is_file()


@pytest.mark.parametrize(
    "text",
    [
        "train using svm, seed -1",
        "train seed 4294967296",
        "fit test size -0.2",
        "use work.csv train regression model export work.csv",
        "classify missing with svm",
    ],
)
def test_invalid_plan_does_not_train(data, text):
    project = Project(data)
    with pytest.raises(ValueError):
        project.plan_workflow(text)
    assert not project.context.is_split


def test_production_svm_and_holdout(data):
    p = Project(data)
    report = p.auto(
        'Estimate the "sale price" using SVR, hold out 25%', mode="production"
    )
    assert report["model_used"] == "svm_regressor"
    assert 0 <= report["stability"]["stability_score"] <= 1
    assert len(p.context.get_y_test()) == 10
