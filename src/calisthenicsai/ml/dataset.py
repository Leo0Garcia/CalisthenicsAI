"""PyTorch Dataset and DataLoader construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from calisthenicsai.data.load import keypoint_array
from calisthenicsai.data.schema import LABEL_COLUMN
from calisthenicsai.ml.evaluate import CLASSES
from calisthenicsai.ml.features import mirror, normalise_keypoints


class PoseDataset(Dataset):
    """One item per frame: (51 input numbers, class index).

    With `augment=True` each pose is flipped left to right half of the time. A
    mirrored planche is still a planche, so this gives the network more variety for
    free. Only training data is augmented.

    With `use_confidence=False` each joint's confidence becomes 1 for found and 0 for
    missing. Confidence scores mean different things in different pose models, so a
    network that will be used with another pose model should not rely on them.
    """

    def __init__(self, df: pd.DataFrame, augment: bool = False, use_confidence: bool = True):
        poses = normalise_keypoints(keypoint_array(df))
        if not use_confidence:
            poses[..., 2] = poses[..., 2] > 0
        self.poses = torch.from_numpy(poses)
        self.mirrored = torch.from_numpy(mirror(self.poses.numpy())) if augment else None
        class_index = {name: i for i, name in enumerate(CLASSES)}
        self.labels = torch.from_numpy(
            np.array([class_index[label] for label in df[LABEL_COLUMN]], dtype=np.int64)
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        flip = self.mirrored is not None and torch.rand(()) < 0.5
        pose = self.mirrored[i] if flip else self.poses[i]
        return pose.flatten(), self.labels[i]


def make_loader(dataset: PoseDataset, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    """Serve the dataset in batches. Training data is reshuffled every epoch."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
