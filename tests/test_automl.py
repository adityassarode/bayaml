import os
from pathlib import Path

import pandas as pd

from bayaml import bayaml, list_models, register_model
from bayaml.leaderboard import load_leaderboard


def test_baya_automl_runs_and_persists(tmp_path: Path) -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "y": [0, 0, 0, 1, 1, 1]})

    cwd = Path.cwd()
    try:
        # isolate default persistence location
        os.chdir(tmp_path)
        result = bayaml(df, target="y", config={"folds": 3})
        assert result["best_model"]
        cv = result["cv_results"]["logistic_regression"]
        assert "confusion_matrix" in cv["fold_metrics"][0]
        assert "confusion_matrix" not in cv["mean_metrics"]
        assert isinstance(result["best_score"], float)

        board = load_leaderboard()
        assert len(board) >= 1
        assert board[-1]["run_id"] == result["run_id"]
    finally:
        os.chdir(cwd)


def test_registry_custom_model_registration(monkeypatch) -> None:
    from sklearn.tree import DecisionTreeClassifier

    from bayaml import Project, registry

    data = pd.DataFrame({"x": range(16), "y": [0, 1] * 8})
    project = Project(data, target="y")
    monkeypatch.setattr(registry, "MODEL_REGISTRY", registry.MODEL_REGISTRY.copy())
    register_model("decision_tree_classifier", DecisionTreeClassifier)
    project.split.train_test()
    project.model.create("decision_tree_classifier")
    assert "accuracy" in project.run()
    assert "decision_tree_classifier" in list_models()
