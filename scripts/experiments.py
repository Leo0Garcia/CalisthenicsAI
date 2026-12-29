"""Change one thing about the network at a time and see what happens.

Run with: python scripts/experiments.py              (every experiment, slow)
          python scripts/experiments.py default leak (only the named ones)

Each experiment is trained with three seeds, because one run can be lucky. The data
split stays the same throughout; only the starting weights, batch order, dropout
and mirroring change. Everything is scored on validation data, never on test.
"""

import argparse
from dataclasses import replace

import numpy as np
import torch

from calisthenicsai.config import load_config
from calisthenicsai.data.load import keypoint_array, load_raw
from calisthenicsai.data.schema import COCO17
from calisthenicsai.ml.split import reshuffle_by_frame, split_by_video
from calisthenicsai.ml.train import datasets, fit, smoothed_result

SEEDS = (42, 43, 44)
NO_SAFEGUARDS = {"dropout": 0.0, "weight_decay": 0.0, "mirror": False}

# name: (description, settings changed from config.yaml)
EXPERIMENTS = {
    "default": ("Settings from config.yaml", {}),
    "lr_high": ("Learning rate 100x higher (0.1)", {"learning_rate": 0.1}),
    "lr_low": ("Learning rate 100x lower (0.00001)", {"learning_rate": 0.00001}),
    "no_mirror": ("No mirrored poses", {"mirror": False}),
    "raw": ("No mirrored poses, no normalisation", {"mirror": False}),
    "too_long": (
        "60 epochs, no dropout, weight decay, mirroring or early stopping",
        {**NO_SAFEGUARDS, "max_epochs": 60, "patience": 60},
    ),
    "leak": ("Frames split at random instead of by video", {}),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help=f"any of: {', '.join(EXPERIMENTS)}")
    names = parser.parse_args().names or list(EXPERIMENTS)

    cfg = load_config()
    train_frames, val_frames, _test = split_by_video(load_raw(), cfg.seed)

    for name in names:
        description, changes = EXPERIMENTS[name]
        settings = replace(cfg.training, **changes)
        train, val = train_frames, val_frames
        if name == "leak":
            train, val = reshuffle_by_frame(train, val, cfg.seed)
        train_set, val_set = datasets(train, val, settings)
        if name == "raw":
            for part, frames in [(train_set, train), (val_set, val)]:
                part.poses = torch.from_numpy(keypoint_array(frames)[:, : len(COCO17)])
        runs = [fit(train_set, val_set, settings, seed) for seed in SEEDS]
        f1 = np.array([r.validation.macro_f1 for r in runs])
        accuracy = np.array([r.validation.accuracy for r in runs])
        print(f"\n{name}: {description}")
        print(f"  best-epoch macro-F1 {f1.mean():.3f}  (runs: {', '.join(f'{v:.3f}' for v in f1)})")
        print(f"  best-epoch accuracy {accuracy.mean():.3f}")
        if name != "leak":  # shuffled frames have no neighbours to average over
            smoothed = [smoothed_result(r.model, val_set, val, cfg.smoothing_window) for r in runs]
            print(f"  smoothed macro-F1   {np.mean([s.macro_f1 for s in smoothed]):.3f}")
            print(f"  smoothed accuracy   {np.mean([s.accuracy for s in smoothed]):.3f}")
        print(f"  best epochs {[r.best_epoch for r in runs]}")
        for key in ("train_loss", "val_loss", "val_macro_f1"):
            first = np.mean([r.history[key][0] for r in runs])
            last = np.mean([r.history[key][-1] for r in runs])
            print(f"  {key:12s} first epoch {first:.3f}   last epoch {last:.3f}", flush=True)


if __name__ == "__main__":
    main()
