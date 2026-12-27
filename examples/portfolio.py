"""Build an offline, shareable report from real Iris model runs."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from bayaml import Project, compare_models


def experiment(workspace: str) -> dict:
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(columns={"target": "species"})
    # Recreate the exact holdout used by the workflow. Search only the training rows.
    train, test = train_test_split(
        df, test_size=0.2, stratify=df.species, random_state=42
    )
    search = compare_models(
        train,
        "species",
        models=["logistic_regression", "random_forest_classifier", "svm_classifier"],
        param_grids={"logistic_regression": {"max_iter": [500]}},
        folds=5,
        seed=42,
        workspace=workspace,
    )
    winner = search["leaderboard"][0]
    model = {
        "svm_classifier": "an SVM",
        "logistic_regression": "logistic regression",
        "random_forest_classifier": "a random forest",
    }[winner["model"]]
    instruction = f"Classify species with {model}, hold out 20%, seed 42"
    project = Project(df, workspace=workspace)
    plan = project.plan_workflow(instruction, model_params=winner["params"])
    result = project.execute_workflow(plan)
    assert project.context.get_X_test().index.equals(test.index)
    assert result["model_used"] == winner["model"]
    return {
        "instruction": instruction,
        "steps": [step.name for step in plan.steps],
        "hash": plan.plan_hash,
        "features": df.shape[1] - 1,
        "train": len(train),
        "test": len(test),
        "classes": iris.target_names.tolist(),
        "metrics": result["metrics"],
        "rows": [
            {
                "name": row["model"],
                "score": row["score"],
                "folds": [
                    fold["accuracy"]
                    for fold in search["cv_results"][row["model"]]["fold_metrics"]
                ],
            }
            for row in search["leaderboard"]
        ],
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    logo = (root / "docs/source/_static/bayaml.png").read_bytes()
    with TemporaryDirectory() as workspace:
        report = experiment(workspace)
    html = template.replace("__RESULTS__", json.dumps(report, allow_nan=False))
    html = html.replace("__LOGO__", base64.b64encode(logo).decode("ascii"))
    Path("bayaml-report.html").write_text(html, encoding="utf-8")
    print(report["rows"], report["metrics"])


if __name__ == "__main__":
    main()
