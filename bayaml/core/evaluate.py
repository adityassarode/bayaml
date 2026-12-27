from __future__ import annotations

import json
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from tabulate import tabulate

from ..context import Context


class EvaluateModule:
    def __init__(self, context: Context) -> None:
        self._ctx = context

    def _y(self) -> tuple[Any, Any]:
        if self._ctx.get_predictions() is None:
            raise RuntimeError(
                "No predictions found. Run project.model.predict() before evaluation."
            )
        if self._ctx.get_prediction_scope() != "test":
            raise RuntimeError(
                "Run project.model.predict() to restore test predictions."
            )
        _, _, _, y_test = self._ctx.get_split_data()
        return y_test, self._ctx.get_predictions()

    def _format_output(self, metrics: dict, mode: str):

        self._ctx.set_metrics(metrics)
        numeric_values = [
            v
            for v in metrics.values()
            if isinstance(v, (int, float, np.integer, np.floating))
        ]

        if mode == "dict":
            return metrics

        if mode == "original":
            print("\n===== Model Evaluation =====")
            if "mse" in metrics:
                print("Mean Squared Error:", metrics.get("mse"))
            if "r2" in metrics:
                print("R2 Score:", metrics.get("r2"))
            if "accuracy" in metrics:
                print("Accuracy:", metrics.get("accuracy"))
            return metrics

        if mode == "pretty":
            print("\n===== Evaluation Report =====")
            for k, v in metrics.items():
                if isinstance(v, (int, float, np.integer, np.floating)):
                    print(f"{k.replace('_', ' ').title():<25}: {v:.6f}")
                else:
                    print(f"{k.replace('_', ' ').title():<25}: {v}")
            return metrics

        if mode == "full":
            print("\n===== FULL METRICS REPORT =====")
            for k, v in metrics.items():
                print(f"{k:<25} -> {v}")
            print("\nTotal Metrics:", len(metrics))

            return metrics

        if mode == "sklearn":
            print(
                tabulate(
                    metrics.items(),
                    headers=["Metric", "Score"],
                    tablefmt="simple",
                )
            )
            return metrics

        if mode == "table":
            print(
                tabulate(
                    metrics.items(),
                    headers=["Metric", "Value"],
                    tablefmt="grid",
                )
            )
            return metrics

        if mode == "pandas":
            df = pd.DataFrame(
                metrics.items(),
                columns=["Metric", "Value"],
            )
            print(df)
            return df

        if mode == "numpy":
            arr = np.array(numeric_values)
            print("NumPy Metrics Array:")
            print(arr)
            return arr

        if mode == "json":
            print(json.dumps(metrics, indent=4))
            return metrics

        if mode == "markdown":
            print(
                tabulate(
                    metrics.items(),
                    headers=["Metric", "Value"],
                    tablefmt="github",
                )
            )
            return metrics

        if mode == "latex":
            df = pd.DataFrame(
                metrics.items(),
                columns=["Metric", "Value"],
            )
            print(df.to_latex(index=False))
            return metrics

        if mode == "diagnostic":
            print("\n===== Diagnostic Report =====")
            print("Metric Count:", len(metrics))

            print("Test rows:", len(self._ctx.get_y_test()))
            print("Estimator:", type(self._ctx.get_model()).__name__)
            print("Split seed:", self._ctx.get_seed())
            if "confusion_matrix" in metrics:
                matrix = np.asarray(metrics["confusion_matrix"])
                print("Incorrect predictions:", int(matrix.sum() - matrix.trace()))
                print("Balanced accuracy:", metrics["balanced_accuracy"])
            else:
                print("Mean absolute error:", metrics["mae"])
                print("Mean residual:", metrics["residual_mean"])
            return metrics

        raise ValueError(f"Unknown mode: {mode}")

    def classification(self, mode="dict"):
        y_true, y_pred = self._y()

        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(
                y_true, y_pred, average="weighted", zero_division=0
            ),
            "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            # Balanced accuracy averages recall over classes present in the test set.
            "balanced_accuracy": recall_score(
                y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0
            ),
            "matthews_corrcoef": matthews_corrcoef(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }

        model = self._ctx.get_model()
        if hasattr(model, "predict_proba") and len(getattr(model, "classes_", ())) > 1:
            probabilities = model.predict_proba(self._ctx.get_X_test())
            classes = model.classes_
            if np.isin(y_true, classes).all():
                metrics["log_loss"] = log_loss(y_true, probabilities, labels=classes)
                if len(np.unique(y_true)) == len(classes):
                    scores = probabilities[:, 1] if len(classes) == 2 else probabilities
                    metrics["roc_auc"] = roc_auc_score(
                        y_true, scores, multi_class="ovr"
                    )

        return self._format_output(metrics, mode)

    def regression(self, mode="dict"):
        y_true, y_pred = self._y()

        residuals = y_true - y_pred

        metrics = {
            "mse": mean_squared_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "mae": mean_absolute_error(y_true, y_pred),
            "median_ae": median_absolute_error(y_true, y_pred),
            "explained_variance": explained_variance_score(y_true, y_pred),
            "max_error": max_error(y_true, y_pred),
            "residual_mean": float(np.mean(residuals)),
            "residual_std": float(np.std(residuals)),
            "residual_variance": float(np.var(residuals)),
        }

        # A single observation has no defined R². Keep JSON output finite.
        if len(y_true) >= 2:
            metrics["r2"] = r2_score(y_true, y_pred)

        return self._format_output(metrics, mode)

    def custom_metric(
        self, fn: Callable[[Any, Any], float], name: str = "custom_metric"
    ) -> float:
        y_true, y_pred = self._y()
        value = float(fn(y_true, y_pred))
        current = self._ctx.get_metrics()
        current[name] = value
        self._ctx.set_metrics(current)
        return value

    # compatibility aliases
    def evaluate_classifier(self) -> Dict[str, Any]:
        return self.classification()

    def evaluate_regressor(self) -> Dict[str, float]:
        return self.regression()
