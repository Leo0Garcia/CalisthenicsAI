"""Metrics on held-out data: accuracy, macro-F1, per-class scores, confusion matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from calisthenicsai.data.schema import SKILLS

# Fixed class order, so every table and confusion matrix lines up across runs.
CLASSES: list[str] = sorted(SKILLS)


@dataclass(frozen=True)
class Evaluation:
    accuracy: float
    macro_f1: float
    per_class: pd.DataFrame  # precision, recall, f1 and support for each class
    confusion: np.ndarray  # rows are true classes, columns are predictions

    def summary(self) -> str:
        return f"accuracy {self.accuracy:.3f}   macro-F1 {self.macro_f1:.3f}"


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Evaluation:
    """Compare predicted labels with true labels.

    accuracy is the share of frames predicted correctly. macro-F1 is the plain
    average of each class's F1, so a small class counts as much as a large one.
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average=None, zero_division=0
    )
    per_class = pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "frames": support}, index=CLASSES
    )
    return Evaluation(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
        per_class=per_class,
        confusion=confusion_matrix(y_true, y_pred, labels=CLASSES),
    )
