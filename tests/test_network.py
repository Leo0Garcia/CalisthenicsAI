from dataclasses import replace

import numpy as np
import pytest
import torch

from calisthenicsai.config import load_config
from calisthenicsai.data.schema import LABEL_COLUMN
from calisthenicsai.ml.dataset import PoseDataset, make_loader
from calisthenicsai.ml.evaluate import CLASSES
from calisthenicsai.ml.model import INPUT_SIZE, SkillNet
from calisthenicsai.ml.train import fit


def test_dataset_item_shapes_and_label(tiny_df):
    data = PoseDataset(tiny_df)
    x, y = data[1]
    assert len(data) == 6
    assert x.shape == (INPUT_SIZE,)
    assert CLASSES[y] == tiny_df[LABEL_COLUMN].iloc[1]


def test_only_augmented_dataset_changes_between_reads(tiny_df):
    plain, augmented = PoseDataset(tiny_df), PoseDataset(tiny_df, augment=True)
    torch.manual_seed(0)
    assert all(torch.equal(plain[0][0], plain[0][0]) for _ in range(20))
    assert len({tuple(augmented[0][0].tolist()) for _ in range(20)}) == 2


def test_loader_covers_every_frame_once(tiny_df):
    loader = make_loader(PoseDataset(tiny_df), batch_size=4, shuffle=True)
    assert [len(y) for _, y in loader] == [4, 2]


def test_model_outputs_one_score_per_class():
    assert SkillNet()(torch.zeros(3, INPUT_SIZE)).shape == (3, len(CLASSES))


def test_network_can_memorise_a_tiny_dataset(tiny_df):
    """If the training loop is wired up correctly, six frames are easy to memorise."""
    cfg = replace(load_config().training, dropout=0.0, mirror=False, max_epochs=100, patience=100)
    data = PoseDataset(tiny_df)
    result = fit(data, data, cfg, seed=0)
    assert result.validation.accuracy == 1.0
    assert result.history["train_loss"][-1] < result.history["train_loss"][0]


def test_same_seed_gives_same_result(tiny_df):
    cfg = replace(load_config().training, max_epochs=3)
    data = PoseDataset(tiny_df, augment=True)
    runs = [fit(data, data, cfg, seed=1).history["train_loss"] for _ in range(2)]
    assert np.array(runs[0]) == pytest.approx(np.array(runs[1]))
