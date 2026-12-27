"""Exercise the public examples from the checkout in an isolated workspace."""

import re
from pathlib import Path


def test_readme_examples():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    blocks = re.findall(r"```python\n(.*?)```", readme.read_text(encoding="utf-8"), re.S)
    assert len(blocks) >= 3
    for block in blocks:
        exec(compile(block, str(readme), "exec"), {})
    assert Path("iris.pdf").read_bytes().startswith(b"%PDF")
    assert Path("runs/leaderboard.json").exists()
    assert list(Path("runs/tracking").glob("*/run.json"))
