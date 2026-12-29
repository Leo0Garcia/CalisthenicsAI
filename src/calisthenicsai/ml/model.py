"""Neural network definition."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from calisthenicsai.data.schema import CHANNELS, COCO17
from calisthenicsai.ml.evaluate import CLASSES

INPUT_SIZE = len(COCO17) * len(CHANNELS)  # 17 joints x (x, y, confidence) = 51


class SkillNet(nn.Module):
    """A multilayer perceptron: 51 keypoint values in, one score per class out.

    Each hidden layer is Linear -> ReLU -> Dropout. The output is raw scores
    (logits), not probabilities, because nn.CrossEntropyLoss applies softmax itself.
    """

    def __init__(self, hidden_sizes: Sequence[int] = (256, 128), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        size = INPUT_SIZE
        for hidden in hidden_sizes:
            layers += [nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(dropout)]
            size = hidden
        layers.append(nn.Linear(size, len(CLASSES)))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
