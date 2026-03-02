from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    report: str
    confusion: list[list[int]]


def evaluate(y_true, y_pred) -> Metrics:
    return Metrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        report=classification_report(y_true, y_pred),
        confusion=confusion_matrix(y_true, y_pred).tolist(),
    )

