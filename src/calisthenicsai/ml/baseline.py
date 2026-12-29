"""Baseline classifier: logistic regression on joint-angle features.

Run with: python -m calisthenicsai.ml.baseline

The baseline is the number the neural network has to beat. It is scored on the
validation set only; the test set stays untouched until the end of the project.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from calisthenicsai.config import load_config
from calisthenicsai.data.load import keypoint_array, load_raw
from calisthenicsai.data.schema import LABEL_COLUMN, VIDEO_COLUMN
from calisthenicsai.ml.evaluate import CLASSES, Evaluation, evaluate
from calisthenicsai.ml.features import angle_features
from calisthenicsai.ml.smooth import smooth_probabilities
from calisthenicsai.ml.split import split_by_video
from calisthenicsai.viz.plots import plot_confusion_matrix


def features_and_labels(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """X: one row of angle features per frame. y: that frame's label."""
    return angle_features(keypoint_array(df)), df[LABEL_COLUMN].to_numpy()


def build_baseline(seed: int) -> Pipeline:
    """Three steps, each fitted on training data only.

    1. Fill missing features with that feature's median, and add a 0/1 column
       saying it was missing, so "the pose model lost the ankles" is usable signal.
    2. Rescale every feature to mean 0 and spread 1, so no feature dominates
       because of its units.
    3. Logistic regression: one weighted sum of the features per class, turned
       into probabilities with softmax.
    """
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("classify", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )


def run_baseline(train: pd.DataFrame, val: pd.DataFrame, seed: int) -> tuple[Pipeline, Evaluation]:
    """Fit on train, score on val."""
    x_train, y_train = features_and_labels(train)
    x_val, y_val = features_and_labels(val)
    model = build_baseline(seed).fit(x_train, y_train)
    return model, evaluate(y_val, model.predict(x_val))


def majority_class_score(train: pd.DataFrame, val: pd.DataFrame) -> Evaluation:
    """The floor: always predict the most common training class."""
    x_train, y_train = features_and_labels(train)
    x_val, y_val = features_and_labels(val)
    dummy = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    return evaluate(y_val, dummy.predict(x_val))


if __name__ == "__main__":
    cfg = load_config()
    train, val, _test = split_by_video(load_raw(), cfg.seed)

    floor = majority_class_score(train, val)
    model, result = run_baseline(train, val, cfg.seed)

    print(f"Validation set: {len(val)} frames")
    print(f"Always predict the most common class:  {floor.summary()}")
    print(f"Logistic regression on joint angles:   {result.summary()}")

    x_val, y_val = features_and_labels(val)
    smoothed = smooth_probabilities(
        model.predict_proba(x_val), val[VIDEO_COLUMN].to_numpy(), cfg.smoothing_window
    )
    smoothed_result = evaluate(y_val, model.classes_[smoothed.argmax(axis=1)])
    print(f"The same, smoothed over time:          {smoothed_result.summary()}")
    print()
    print(result.per_class.round(3).to_string())

    figure = cfg.figures_dir / "baseline_val_confusion.png"
    plot_confusion_matrix(result.confusion, CLASSES, normalise=True, path=figure)
    print(f"\nSaved {figure}")
