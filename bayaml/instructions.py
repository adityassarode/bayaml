"""Parse a small, explicit vocabulary of local training instructions."""

from __future__ import annotations

import re
from typing import Any

_COLUMN = r"""(?:"([^"]+)"|'([^']+)'|([\w.-]+))"""
_TARGET = re.compile(
    rf"""\b(?:predict|classify|estimate|forecast|target(?:\s+column)?(?:\s+is)?|label)
    (?:\s*[:=]\s*|\s+)(?:the\s+)?{_COLUMN}|\b(?:treat|use|set)\s+{_COLUMN}\s+as\s+(?:the\s+)?(?:target|label)\b""",
    re.I | re.X,
)
_MODELS = {
    "random_forest": r"random[ _-]*forest|rf",
    "logistic_regression": r"logistic[ _-]*regression|logreg",
    "linear_regression": r"linear[ _-]*regression|ordinary least squares",
    "svm": r"support vector machine|svm|svc|svr",
}


def _unique(values, field):
    found = set(values)
    if len(found) > 1:
        raise ValueError(f"Conflicting {field} choices: {sorted(found)}")
    return next(iter(found), None)


def parse_training(text: str) -> dict[str, Any]:
    """Extract task, model, target, split and seed without accessing data."""
    if not text or re.search(
        r"\b(?:do not|don't|don’t|never|without|avoid|skip|not|no)\b", text, re.I
    ):
        raise ValueError("Use a positive training instruction. Omit unwanted steps.")
    targets = []
    for match in _TARGET.finditer(text):
        target = next(value for value in match.groups() if value).rstrip(".,")
        if target.lower() not in {"using", "with", "as", "from", "and", "train", "for"}:
            targets.append(target)
    target = _unique(targets, "target")
    # Column names and paths should not select a model or task.
    words = re.sub(
        r""""[^"]+"|'[^']+'|\S+\.(?:csv|xlsx|json|pdf)\b""", " ", text.lower()
    )
    words = words.replace("_", " ")
    model = _unique(
        (
            name
            for name, pattern in _MODELS.items()
            if re.search(rf"\b(?:{pattern})\b", words)
        ),
        "model",
    )
    tasks = []
    if model == "logistic_regression" or re.search(
        r"\b(classif(?:y|ier|ication)|svc)\b", words
    ):
        tasks.append("classification")
    if model == "linear_regression" or re.search(
        r"\b(regressor|estimate|forecast|svr|regression)\b",
        re.sub(r"logistic[ -]*regression", "", words),
    ):
        tasks.append("regression")
    task = _unique(tasks, "task")
    if not (target or task or model or re.search(r"\b(train|fit|evaluate)\b", words)):
        raise ValueError(
            "Specify a training action, for example 'classify species with random forest'."
        )
    if re.search(r"\b(?:xgboost|lightgbm|knn|decision tree|neural net\w*)\b", words):
        raise ValueError(
            "Unsupported model in instruction. Use a registered model in Python."
        )
    if re.search(
        r"\b(?:hold[ -]?out|reserve|test size|seed|random state)\s*[:=]?\s*-\d", words
    ):
        raise ValueError("Split sizes and seeds cannot be negative.")
    splits = []
    for train, test in re.findall(r"\b(\d+)\s*[/:]\s*(\d+)\s+split\b", words):
        if int(train) + int(test) != 100:
            raise ValueError("Split percentages must sum to 100.")
        splits.append(int(test) / 100)
    for value in re.findall(
        r"(?:hold[ -]?out|reserve|test(?: size| split)?)\s*[:=]?\s*(\d+(?:\.\d+)?%?)",
        words,
    ):
        splits.append(float(value[:-1]) / 100 if value.endswith("%") else float(value))
    for value in re.findall(
        r"(\d+(?:\.\d+)?)%\s+(?:(?:for|as)\s+)?test(?:ing)?\b", words
    ):
        splits.append(float(value) / 100)
    size = _unique(splits, "test size")
    if size is not None and not 0 < size < 1:
        raise ValueError("Test size must be between 0 and 1, e.g. hold out 25%.")
    seed = _unique(
        map(int, re.findall(r"\b(?:seed|random state)\s*[:=]?\s*(\d+)\b", words)),
        "seed",
    )
    return dict(target=target, model_name=model, task=task, test_size=size, seed=seed)
