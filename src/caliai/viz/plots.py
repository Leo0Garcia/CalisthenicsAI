"""Plotting helpers. Each returns the Figure and saves it if a path is given."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from caliai.data.schema import EDGES, joint_index  # noqa: E402


def _finish(fig: plt.Figure, path: Path | None) -> plt.Figure:
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig


def plot_skeleton(
    keypoints: np.ndarray,
    ax: plt.Axes | None = None,
    min_confidence: float = 0.05,
    title: str | None = None,
) -> plt.Axes:
    """Draw one frame. `keypoints` has shape (joints, 3): x, y, confidence.

    Joints below `min_confidence` are skipped, since the pose model did not find them.
    The y axis is flipped because image coordinates grow downwards.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(3, 3))
    seen = keypoints[:, 2] >= min_confidence
    for a, b in EDGES:
        i, j = joint_index(a), joint_index(b)
        if seen[i] and seen[j]:
            ax.plot(keypoints[[i, j], 0], keypoints[[i, j], 1], color="tab:blue", linewidth=2)
    ax.scatter(keypoints[seen, 0], keypoints[seen, 1], s=12, color="tab:red", zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def plot_confusion_matrix(
    matrix: np.ndarray,
    labels: Sequence[str],
    normalise: bool = False,
    path: Path | None = None,
) -> plt.Figure:
    """Heatmap of a confusion matrix: rows are true classes, columns are predictions.

    With `normalise=True` each row is divided by its total, so the diagonal shows recall.
    """
    matrix = np.asarray(matrix, dtype=float)
    if normalise:
        totals = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
    fig, ax = plt.subplots(figsize=(0.7 * len(labels) + 2, 0.7 * len(labels) + 1.5))
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(image, ax=ax, fraction=0.046)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    threshold = matrix.max() / 2 if matrix.size else 0
    for (r, c), value in np.ndenumerate(matrix):
        text = f"{value:.2f}" if normalise else f"{int(value)}"
        ax.text(c, r, text, ha="center", va="center", fontsize=7,
                color="white" if value > threshold else "black")
    return _finish(fig, path)


def plot_history(history: Mapping[str, Sequence[float]], path: Path | None = None) -> plt.Figure:
    """Line plot of per-epoch values, e.g. {"train_loss": [...], "val_loss": [...]}.

    Series whose name contains "loss" go on the left panel, everything else on the right.
    """
    losses = {k: v for k, v in history.items() if "loss" in k}
    others = {k: v for k, v in history.items() if "loss" not in k}
    panels = [p for p in (losses, others) if p]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.5), squeeze=False)
    for ax, series in zip(axes[0], panels):
        for name, values in series.items():
            ax.plot(range(1, len(values) + 1), values, label=name)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    return _finish(fig, path)
