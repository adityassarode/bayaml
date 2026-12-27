from __future__ import annotations

from typing import Any, List

from ...registry import get_model, list_models
from ..base_backend import BaseBackend


class SklearnBackend(BaseBackend):
    @property
    def name(self) -> str:
        return "sklearn"

    @property
    def version(self) -> str:
        return "1"

    def available_models(self) -> List[str]:
        return list_models()

    def create_model(self, model_type: str, **kwargs: Any) -> Any:
        if model_type not in list_models():
            raise ValueError(f"Unknown model '{model_type}'.")
        return get_model(model_type)(**kwargs)

    def train(self, model: Any, X_train: Any, y_train: Any, *, seed: int, **kwargs: Any) -> Any:
        if hasattr(model, "get_params"):
            params = model.get_params()
            if "random_state" in params and params.get("random_state") is None:
                try:
                    model.set_params(random_state=seed)
                except Exception:
                    pass
        model.fit(X_train, y_train, **kwargs)
        return model

    def predict(self, model: Any, X: Any) -> Any:
        return model.predict(X)
