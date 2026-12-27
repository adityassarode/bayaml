"""Exercise the public examples from the checkout in an isolated workspace."""

import re
from pathlib import Path


def test_readme_examples():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    blocks = re.findall(
        r"```python\n(.*?)```", readme.read_text(encoding="utf-8"), re.S
    )
    assert len(blocks) >= 3
    for block in blocks:
        exec(compile(block, str(readme), "exec"), {})
    assert Path("iris.pdf").read_bytes().startswith(b"%PDF")
    assert Path("runs/leaderboard.json").exists()
    assert list(Path("runs/tracking").glob("*/run.json"))


def test_readme_screenshots_and_examples():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    images = re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", readme)
    assert images
    for description, url in images:
        assert description.strip(), url
        prefix = "https://raw.githubusercontent.com/adityassarode/bayaml/main/"
        assert url.startswith(prefix), url
        assert (root / url[len(prefix) :]).is_file(), url

    for path in re.findall(
        r"github\.com/adityassarode/bayaml/(?:blob|tree)/main/(examples/[^)]+)", readme
    ):
        assert (root / path).exists(), path


def test_quickstart_workflows_agree():
    """Check that the three documented interfaces give the same predictions."""
    from runpy import run_path

    import numpy as np

    from bayaml import Project

    gallery = Path(__file__).resolve().parents[1] / "examples" / "gallery"
    demo = run_path(str(gallery / "digits.py"))
    expected = demo["project"].context.get_predictions()
    assert len(expected) == len(demo["X_test"]) == 360
    assert demo["results"].index.equals(demo["X_test"].index)

    digits = demo["digits"]
    language = Project(digits, workspace="runs")
    plan = language.plan_workflow(
        "Classify digit with a random forest, hold out 20%, seed 42, evaluate as dict"
    )
    language.execute_workflow(plan)

    digits.to_csv("digits.csv", index=False)
    configured = Project.from_config(gallery / "digits.yaml")
    configured.run()

    for project in (language, configured):
        assert project.context.get_X_test().index.equals(demo["X_test"].index)
        np.testing.assert_array_equal(project.context.get_predictions(), expected)
