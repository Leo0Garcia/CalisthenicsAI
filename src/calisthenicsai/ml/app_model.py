"""The network behind the camera app: names the skill and its progression, from any side.

Run with: python -m calisthenicsai.ml.app_model

It differs from the main network in three ways:

- It has two answers: the family (front lever, handstand, ...) and the stage (tuck,
  straddle, full, ...). They share their hidden layers.
- It trains on the dataset plus poses of a simulated athlete filmed from random camera
  positions (athlete.py), because the dataset has no progressions and few odd angles.
- It sees only whether each joint was found, not how confident the pose model was, so it
  works with pose models other than the one that made the dataset.

The main network and its test score are separate and unaffected.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from calisthenicsai.config import ROOT, load_config
from calisthenicsai.data.load import keypoint_array, load_raw
from calisthenicsai.data.schema import (
    COCO17,
    FRAME_COLUMN,
    LABEL_COLUMN,
    SKILLS,
    VIDEO_COLUMN,
    joint_index,
)
from calisthenicsai.ml.athlete import FAMILY_STAGES, STAGES, generate
from calisthenicsai.ml.features import ASPECT_RATIO, mirror, normalise_keypoints
from calisthenicsai.ml.progressions import (
    FAMILIES,
    clear_stage,
    frames_to_hold,
    hold_stage,
    relabel,
)
from calisthenicsai.ml.split import split_by_video, video_table

NAMES = {
    **SKILLS,
    "hs": "handstand",
    "lsit": "L-sit",
    "feet": "feet on the floor",
    "seat": "sitting on the floor",
}
# The 17 COCO joints plus heels and toes, which show whether a foot is on the floor. The
# app's pose model (RTMPose, 26 points) finds all of them, and so does the dataset.
JOINTS: list[str] = [
    *COCO17,
    "LBigToe", "RBigToe", "LSmallToe", "RSmallToe", "LHeel", "RHeel",
]  # fmt: skip
INPUT_SIZE = len(JOINTS) * 3

UNKNOWN = -100  # label that nn.CrossEntropyLoss skips

HIDDEN = (384, 192)
DROPOUT = 0.2
BATCH = 512
EPOCHS = 25
POSES_PER_STAGE = 2000
REPEAT_FOUND = 5


class AppNet(nn.Module):
    """Shared hidden layers with one output layer for the family and one for the stage."""

    def __init__(self):
        super().__init__()
        self.first = nn.Linear(INPUT_SIZE, HIDDEN[0])
        self.second = nn.Linear(HIDDEN[0], HIDDEN[1])
        self.family = nn.Linear(HIDDEN[1], len(FAMILIES))
        self.stage = nn.Linear(HIDDEN[1], len(STAGES))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.dropout(torch.relu(self.first(x)))
        x = self.dropout(torch.relu(self.second(x)))
        return self.family(x), self.stage(x)


def inputs(keypoints: np.ndarray) -> torch.Tensor:
    """Normalised poses with 1 or 0 for "this joint was found" in place of confidence."""
    x = normalise_keypoints(keypoints, joints=JOINTS)
    x[..., 2] = x[..., 2] > 0
    return torch.from_numpy(x)


@dataclass
class Poses:
    """Network inputs (frames, 23, 3) with family and stage indices, and how much each
    frame counts when learning the stage."""

    x: torch.Tensor
    family: torch.Tensor
    stage: torch.Tensor
    weight: torch.Tensor

    @classmethod
    def build(cls, keypoints: np.ndarray, families: np.ndarray, stages: np.ndarray) -> Poses:
        x = inputs(keypoints)
        family = [FAMILIES.index(f) for f in families]
        # "No skill" and single-version skills have no progression to learn.
        stage = [
            STAGES.index(s) if s and f in FAMILY_STAGES else UNKNOWN
            for f, s in zip(families, stages)
        ]
        return cls(x, torch.tensor(family), torch.tensor(stage), torch.ones(len(x)))

    def __len__(self) -> int:
        return len(self.x)

    @classmethod
    def join(cls, parts: list[Poses]) -> Poses:
        names = ("x", "family", "stage", "weight")
        return cls(*(torch.cat([getattr(p, name) for p in parts]) for name in names))


def real_poses(df: pd.DataFrame, repeat_found: int = 1) -> Poses:
    """Dataset frames, with handstands, L-sits and tucks picked out of the "none" frames.

    There are only a few hundred of those among 70,000 frames. `repeat_found` shows each
    one several times per epoch so that they are not drowned out.

    About 20,000 real frames show a full skill and 400 a straddle, and every one with a leg
    hidden is a full. So that this does not teach "one leg in view means full", all real
    frames of a version together count for at most `POSES_PER_STAGE` simulated ones.
    """
    keypoints = keypoint_array(df)
    video_family = df[VIDEO_COLUMN].map(video_table(df)).to_numpy()
    labels = df[LABEL_COLUMN].to_numpy()
    video, frame = df[VIDEO_COLUMN].to_numpy(), df[FRAME_COLUMN].to_numpy()
    to_hold = frames_to_hold(video, frame, labels)
    families, keep = relabel(keypoints, labels, video_family, to_hold)
    stages = hold_stage(clear_stage(keypoints, families), families, video, frame)
    found = keep & (families != labels)
    rows = np.concatenate([np.flatnonzero(keep), *[np.flatnonzero(found)] * (repeat_found - 1)])
    poses = Poses.build(keypoints[rows], families[rows], stages[rows])
    for stage in range(len(STAGES)):
        same = poses.stage == stage
        poses.weight[same] = min(1, POSES_PER_STAGE / max(int(same.sum()), 1))
    return poses


def simulated_poses(per_stage: int, seed: int) -> Poses:
    return Poses.build(*generate(per_stage, np.random.default_rng(seed)))


@torch.no_grad()
def predict(model: AppNet, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Family and stage indices for each pose."""
    model.eval()
    family, stage = model(x.flatten(1))
    return family.argmax(1), stage.argmax(1)


def balanced_accuracy(true: torch.Tensor, predicted: torch.Tensor) -> float:
    """Average share found per class, so that common classes do not dominate."""
    return float(np.mean([(predicted[true == c] == c).float().mean() for c in true.unique()]))


def scores(model: AppNet, poses: Poses) -> dict[str, float]:
    family, stage = predict(model, poses.x)
    known = poses.stage != UNKNOWN
    return {
        "family": balanced_accuracy(poses.family, family),
        "stage": balanced_accuracy(poses.stage[known], stage[known]),
    }


def fit(train: Poses, checks: dict[str, Poses], seed: int, verbose: bool = False) -> AppNet:
    """Train for a fixed number of epochs while the learning rate falls to zero.

    `checks` are only printed. Picking the best epoch by validation score, as the main
    network does, would be unreliable here: some progressions have few real examples, so
    their score jumps around.
    """
    torch.manual_seed(seed)
    model = AppNet()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, EPOCHS)
    loss_fn = nn.CrossEntropyLoss()
    stage_losses = nn.CrossEntropyLoss(ignore_index=UNKNOWN, reduction="none")
    flipped = torch.from_numpy(mirror(train.x.numpy(), JOINTS))

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for rows in torch.randperm(len(train)).split(BATCH):
            flip = torch.rand(len(rows), 1, 1) < 0.5
            x = torch.where(flip, flipped[rows], train.x[rows])
            family, stage = model(x.flatten(1))
            weight = train.weight[rows] * (train.stage[rows] != UNKNOWN)
            stage_loss = (stage_losses(stage, train.stage[rows]) * weight).sum() / weight.sum()
            loss = loss_fn(family, train.family[rows]) + 0.5 * stage_loss
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        schedule.step()
        if verbose:
            results = {name: scores(model, poses) for name, poses in checks.items()}
            text = "   ".join(f"{n} {r['family']:.3f}/{r['stage']:.3f}" for n, r in results.items())
            print(f"epoch {epoch:2d}   family/stage: {text}", flush=True)
    return model.eval()


def as_dict(model: AppNet) -> dict:
    """Weights and names in the form the browser reads."""

    def layer(linear: nn.Linear) -> dict:
        numbers = {"weight": linear.weight, "bias": linear.bias}
        return {
            k: np.round(v.detach().numpy().astype(float), 5).tolist() for k, v in numbers.items()
        }

    return {
        "families": [{"id": f, "name": NAMES[f], "stages": FAMILY_STAGES.get(f)} for f in FAMILIES],
        "stages": STAGES,
        "joints": JOINTS,
        "hidden": [layer(model.first), layer(model.second)],
        "family": layer(model.family),
        "stage": layer(model.stage),
    }


def main() -> None:
    cfg = load_config()
    train, val, _test = split_by_video(load_raw(), cfg.seed)
    simulated = simulated_poses(POSES_PER_STAGE, seed=cfg.seed)
    data = Poses.join([real_poses(train, REPEAT_FOUND), simulated])
    checks = {"real": real_poses(val), "simulated": simulated_poses(100, seed=cfg.seed + 1)}
    model = fit(data, checks, cfg.seed, verbose=True)
    for name, poses in checks.items():
        result = scores(model, poses)
        print(f"{name}: family {result['family']:.3f}   stage {result['stage']:.3f}")

    cfg.runs_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), cfg.runs_dir / "appnet.pt")
    (ROOT / "web/models/skillnet.json").write_text(json.dumps(as_dict(model)))

    # A few real frames with the expected answers, to check the browser code against.
    rows = np.random.default_rng(cfg.seed).choice(len(val), 20, replace=False)
    keypoints = keypoint_array(val)[rows]
    with torch.no_grad():
        family, stage = model(inputs(keypoints).flatten(1))
    ours = keypoints[:, [joint_index(name) for name in JOINTS]]
    expected = {
        "aspect": ASPECT_RATIO,
        "keypoints": np.round(ours.astype(float), 6).tolist(),
        "family": np.round(family.softmax(1).numpy().astype(float), 5).tolist(),
        "stage": np.round(stage.softmax(1).numpy().astype(float), 5).tolist(),
    }
    (ROOT / "web/tests/expected.json").write_text(json.dumps(expected))


if __name__ == "__main__":
    main()
