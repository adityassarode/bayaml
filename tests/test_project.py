import pandas as pd

from bayaml.project import Project


def test_project_train_classification_flow(tmp_path):
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "y": [0, 0, 0, 1, 1, 1]})
    p = Project(df, target="y", workspace=tmp_path)
    p.split.train_test(test_size=0.33)
    p.model.create("random_forest_classifier", n_estimators=8)
    p.model.train()
    preds = p.model.predict()
    assert len(preds) > 0
    metrics = p.evaluate.classification()
    assert "accuracy" in metrics


def test_train_auto_predict_enables_eval(tmp_path):
    import pandas as pd

    from bayaml.project import Project

    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "y": [0, 0, 0, 1, 1, 1]})
    p = Project(df, target="y", workspace=tmp_path)
    p.split.train_test(test_size=0.33)
    p.model.create("logistic_regression")
    p.model.train()
    metrics = p.evaluate.evaluate_classifier()
    assert "accuracy" in metrics


def test_metrics_survive_tracking_and_use_probabilities(tmp_path):
    import json

    from sklearn.metrics import log_loss

    df = pd.DataFrame({"x": range(16), "label": ["yes", "no"] * 8})
    project = Project(df, target="label", workspace=tmp_path)
    project.split.train_test(test_size=0.5)
    project.model.create("logistic_regression")
    metrics = project.run()
    ctx = project.context
    probabilities = ctx.get_model().predict_proba(ctx.get_X_test())
    assert metrics["log_loss"] == log_loss(ctx.get_y_test(), probabilities)
    assert metrics == ctx.get_metrics()
    run = tmp_path / "tracking" / project.tracker.run_id / "run.json"
    assert json.loads(run.read_text())["metrics"] == metrics


def test_external_predictions_cannot_be_scored_against_holdout(tmp_path):
    import pytest

    df = pd.DataFrame({"x": range(20), "y": [0, 1] * 10})
    project = Project(df, target="y", workspace=tmp_path)
    project.split.train_test()
    project.model.create("logistic_regression")
    project.model.train()
    project.model.predict(df[["x"]].iloc[:4])
    with pytest.raises(RuntimeError, match="restore test predictions"):
        project.evaluate.classification()
    project.model.predict()
    assert "accuracy" in project.evaluate.classification()
