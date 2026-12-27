import json
from pathlib import Path

from bayaml.config import ConfigSchema
from bayaml.project import Project


def _write_data(tmp_path: Path) -> Path:
    data = tmp_path / "data.csv"
    data.write_text("x,y\n1,0\n2,0\n3,1\n4,1\n", encoding="utf-8")
    return data


def test_from_config_with_dict(tmp_path: Path):
    data = _write_data(tmp_path)
    cfg = {
        "data_path": str(data),
        "target": "y",
        "model": "logistic_regression",
        "task": "classification",
    }
    project = Project.from_config(cfg)
    metrics = project.run()
    assert "accuracy" in metrics


def test_from_config_with_path_and_schema(tmp_path: Path):
    data = _write_data(tmp_path)
    cfg_path = tmp_path / "workflow.json"
    cfg_path.write_text(
        json.dumps(
            {
                "data_path": str(data),
                "target": "y",
                "model": "logistic_regression",
                "task": "classification",
            }
        ),
        encoding="utf-8",
    )
    from_path = Project.from_config(str(cfg_path))
    assert from_path.target == "y"

    schema = ConfigSchema(
        data_path=str(data),
        target="y",
        model="logistic_regression",
        task="classification",
    )
    from_schema = Project.from_config(schema)
    assert from_schema.target == "y"


def test_from_config_with_yaml_path(tmp_path: Path):
    data = _write_data(tmp_path)
    cfg_path = tmp_path / "workflow.yaml"
    cfg_path.write_text(
        f"data_path: {data}\ntarget: y\nmodel: logistic_regression\ntask: classification\n",
        encoding="utf-8",
    )
    project = Project.from_config(str(cfg_path))
    metrics = project.run()
    assert "accuracy" in metrics


def test_integer_regression_override(tmp_path):
    project = Project.from_config(
        {
            "data_path": str(_write_data(tmp_path)),
            "target": "y",
            "model": "linear_regression",
            "task": "regression",
            "test_size": 0.5,
        }
    )
    assert "r2" in project.run()


def test_config_custom_workspace_and_parameters(tmp_path):
    data = _write_data(tmp_path)
    project = Project.from_config(
        {
            "data_path": data,
            "target": "y",
            "model": "random_forest_classifier",
            "test_size": 0.5,
            "model_params": {"n_estimators": 11},
            "workspace": "trial",
        }
    )
    project.run()
    assert project.context.get_model().n_estimators == 11
    path = tmp_path / "trial" / "tracking" / project.tracker.run_id / "run.json"
    assert json.loads(path.read_text())["params"]["seed"] == 42
