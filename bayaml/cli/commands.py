from __future__ import annotations

from pathlib import Path
from typing import Any

from bayaml.automl import bayaml as automl_entry
from bayaml.config import load_config
from bayaml.leaderboard import load_leaderboard
from bayaml.project import Project
from bayaml.visualize import plot_leaderboard


def run_from_config(path: Path) -> Project:
    project = Project.from_config(path)
    project.run()
    return project


def run_automl_from_config(path: Path) -> dict[str, Any]:
    cfg = load_config(path)
    if not {"data_path", "target"} <= cfg.keys():
        raise ValueError("AutoML requires data_path and target")
    return automl_entry(data=cfg["data_path"], target=cfg["target"], config=cfg)


def show_leaderboard(workspace: Path | None = None) -> list[dict[str, Any]]:
    return load_leaderboard(workspace)


def visualize_leaderboard() -> None:
    plot_leaderboard()
