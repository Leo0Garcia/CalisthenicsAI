"""Training and validation loops.

Run with: python -m calisthenicsai.ml.train

Trains on the training set, checks the validation set after every epoch, and keeps
the weights from the best epoch. The test set is not used here.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from calisthenicsai.config import TrainingConfig, load_config
from calisthenicsai.data.load import load_raw
from calisthenicsai.data.schema import LABEL_COLUMN, VIDEO_COLUMN
from calisthenicsai.ml.dataset import PoseDataset, make_loader
from calisthenicsai.ml.evaluate import CLASSES, Evaluation, evaluate
from calisthenicsai.ml.model import SkillNet
from calisthenicsai.ml.smooth import smooth_probabilities
from calisthenicsai.ml.split import split_by_video
from calisthenicsai.viz.plots import plot_confusion_matrix, plot_history


@dataclass
class TrainingResult:
    model: SkillNet  # holds the weights from the best epoch
    best_epoch: int
    validation: Evaluation  # at the best epoch
    history: dict[str, list[float]]


def train_one_epoch(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimiser: torch.optim.Optimizer
) -> float:
    """Show the model every training frame once. Returns the average loss."""
    model.train()  # dropout on
    total = 0.0
    for x, y in loader:
        logits = model(x)  # 1. predict
        loss = loss_fn(logits, y)  # 2. measure how wrong the predictions are
        optimiser.zero_grad()  # 3. clear the gradients left from the last batch
        loss.backward()  # 4. backpropagation: how does each weight affect the loss?
        optimiser.step()  # 5. nudge every weight in the direction that lowers it
        total += loss.item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()  # no learning here, so gradients are not needed
def predict(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module
) -> tuple[float, np.ndarray, np.ndarray]:
    """Average loss, true labels and predicted labels over a whole loader."""
    model.eval()  # dropout off
    total, true, predicted = 0.0, [], []
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * len(y)
        true.append(y)
        predicted.append(logits.argmax(dim=1))
    names = np.array(CLASSES)
    return (
        total / len(loader.dataset),
        names[torch.cat(true).numpy()],
        names[torch.cat(predicted).numpy()],
    )


def fit(
    train_set: PoseDataset,
    val_set: PoseDataset,
    cfg: TrainingConfig,
    seed: int,
    verbose: bool = False,
) -> TrainingResult:
    """Train until validation macro-F1 stops improving, then restore the best epoch."""
    torch.manual_seed(seed)  # fixes the starting weights, dropout and mirroring
    train_loader = make_loader(train_set, cfg.batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val_set, 4096, shuffle=False)

    model = SkillNet(cfg.hidden_sizes, cfg.dropout)
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    best_epoch, best, best_weights = 0, None, None
    for epoch in range(1, cfg.max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimiser)
        val_loss, y_true, y_pred = predict(model, val_loader, loss_fn)
        result = evaluate(y_true, y_pred)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(result.macro_f1)
        if verbose:
            print(
                f"epoch {epoch:2d}   train loss {train_loss:.3f}   "
                f"val loss {val_loss:.3f}   val {result.summary()}"
            )

        if best is None or result.macro_f1 > best.macro_f1:
            best_epoch, best = epoch, result
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg.patience:
            break  # early stopping

    model.load_state_dict(best_weights)
    return TrainingResult(model, best_epoch, best, history)


@torch.no_grad()
def predict_probabilities(model: nn.Module, data: PoseDataset) -> np.ndarray:
    """Class probabilities for every frame, in order. Softmax turns scores into these."""
    model.eval()
    return model(data.poses.flatten(start_dim=1)).softmax(dim=1).numpy()


def smoothed_result(
    model: nn.Module, data: PoseDataset, frames: pd.DataFrame, width: int
) -> Evaluation:
    """Score predictions after averaging probabilities over neighbouring frames."""
    probabilities = smooth_probabilities(
        predict_probabilities(model, data), frames[VIDEO_COLUMN].to_numpy(), width
    )
    predicted = np.array(CLASSES)[probabilities.argmax(axis=1)]
    return evaluate(frames[LABEL_COLUMN].to_numpy(), predicted)


def datasets(
    train: pd.DataFrame, val: pd.DataFrame, cfg: TrainingConfig
) -> tuple[PoseDataset, PoseDataset]:
    return (
        PoseDataset(train, augment=cfg.mirror, use_confidence=cfg.use_confidence),
        PoseDataset(val, use_confidence=cfg.use_confidence),
    )


if __name__ == "__main__":
    cfg = load_config()
    train, val, _test = split_by_video(load_raw(), cfg.seed)
    train_set, val_set = datasets(train, val, cfg.training)
    result = fit(train_set, val_set, cfg.training, cfg.seed, verbose=True)

    print(f"\nBest epoch: {result.best_epoch}")
    print(f"Validation, each frame alone:   {result.validation.summary()}")

    final = smoothed_result(result.model, val_set, val, cfg.smoothing_window)
    print(f"Validation, smoothed over time: {final.summary()}\n")
    print(final.per_class.round(3).to_string())

    cfg.runs_dir.mkdir(exist_ok=True)
    torch.save(result.model.state_dict(), cfg.runs_dir / "skillnet.pt")
    plot_history(result.history, path=cfg.figures_dir / "training_curves.png")
    plot_confusion_matrix(
        final.confusion,
        CLASSES,
        normalise=True,
        path=cfg.figures_dir / "network_val_confusion.png",
    )
    print(f"\nSaved weights to {cfg.runs_dir} and figures to {cfg.figures_dir}")
