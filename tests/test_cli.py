import json
import subprocess
import sys
from pathlib import Path


def test_cli_run(tmp_path: Path):
    data = tmp_path / "data.csv"
    data.write_text("x,y\n1,0\n2,0\n3,1\n4,1\n", encoding="utf-8")
    cfg = tmp_path / "workflow.json"
    cfg.write_text(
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

    cmd = [sys.executable, "-m", "bayaml", "run", str(cfg)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_automl_cli_respects_config(tmp_path):
    data = tmp_path / "prices.csv"
    data.write_text("x,y\n" + "".join(f"{i},{2 * i}\n" for i in range(10)))
    cfg = tmp_path / "search.json"
    cfg.write_text(
        json.dumps(
            {
                "data_path": str(data),
                "target": "y",
                "task": "regression",
                "models": ["linear_regression"],
                "folds": 3,
                "param_grids": {"linear_regression": {"fit_intercept": [True, False]}},
            }
        )
    )
    subprocess.run([sys.executable, "-m", "bayaml", "automl", str(cfg)], check=True)
    run = next((tmp_path / "bayaml/tracking").glob("*/run.json"))
    params = json.loads(run.read_text())["params"]
    assert params["models"] == ["linear_regression"]
    assert params["cv_results"]["linear_regression"]["folds"] == 3
    assert params["task"] == "regression"


def test_cli_plan_without_side_effects(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "bayaml",
            "plan",
            "use nonexistent.csv classify species with svm export report.pdf",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    plan = json.loads(result.stdout)
    assert plan["model_name"] == "svm_classifier"
    assert plan["steps"][-1]["params"]["path"] == "report.pdf"
    assert not list(tmp_path.iterdir())
