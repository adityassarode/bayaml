from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ConfigSchema:
    data_path: str
    target: str
    model: str
    task: Literal["classification", "regression"] | None = None
    test_size: float = 0.2
    seed: int = 42
    model_params: dict[str, Any] = field(default_factory=dict)
    workspace: str | None = None
