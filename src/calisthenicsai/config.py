"""Load config.yaml and resolve its paths relative to the repo root."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    seed: int
    dataset_url: str
    dataset_sha256: str
    raw_csv: Path
    figures_dir: Path
    runs_dir: Path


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
    )
