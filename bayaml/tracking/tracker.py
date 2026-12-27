from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from .storage import Storage


class Tracker:
    def __init__(self, root: Path) -> None:
        self.run_id = str(uuid.uuid4())
        self._storage = Storage(root / self.run_id)
        self._params: Dict[str, Any] = {}
        self._metrics: Dict[str, Any] = {}

    def log_param(self, key: str, value: Any) -> None:
        self._params[key] = value

    def log_metric(self, key: str, value: float) -> None:
        self._metrics[key] = float(value)

    def log_metrics(self, metrics: Dict[str, Any]) -> None:
        for k, v in metrics.items():
            if isinstance(v, list):
                self._metrics[k] = v
            else:
                self.log_metric(k, v)

    def finalize(self) -> Path:
        return self._storage.save_json(
            "run",
            {
                "run_id": self.run_id,
                "params": self._params,
                "metrics": self._metrics,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
        )
