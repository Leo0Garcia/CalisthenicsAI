"""Load config.yaml and resolve its paths relative to the repo root."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TrainingConfig:
    hidden_sizes: tuple[int, ...]
    dropout: float
    learning_rate: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int
    mirror: bool
    use_confidence: bool


@dataclass(frozen=True)
class Config:
    seed: int
    dataset_url: str
    dataset_sha256: str
    raw_csv: Path
    figures_dir: Path
    runs_dir: Path
    training: TrainingConfig
    smoothing_window: int


def load_config(path: Path | None = None) -> Config:
    path = path or ROOT / "config.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Config(
        seed=int(raw["seed"]),
        dataset_url=raw["dataset"]["url"],
        dataset_sha256=raw["dataset"]["sha256"],
        raw_csv=ROOT / raw["dataset"]["raw_csv"],
        figures_dir=ROOT / raw["paths"]["figures"],
        runs_dir=ROOT / raw["paths"]["runs"],
        training=TrainingConfig(
            **{**raw["training"], "hidden_sizes": tuple(raw["training"]["hidden_sizes"])}
        ),
        smoothing_window=int(raw["evaluation"]["smoothing_window"]),
    )
