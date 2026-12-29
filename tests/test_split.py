import numpy as np
import pandas as pd
import pytest

from calisthenicsai.config import load_config
from calisthenicsai.data.load import load_raw
from calisthenicsai.data.schema import LABEL_COLUMN, VIDEO_COLUMN
from calisthenicsai.ml.split import class_balance, reshuffle_by_frame, split_by_video, video_table


@pytest.fixture
def many_videos() -> pd.DataFrame:
    """60 videos, 20 per skill, each with two 'none' frames and three skill frames."""
    rows = []
    for skill in ["pl", "fl", "bl"]:
        for i in range(20):
            for frame, label in enumerate(["none", skill, skill, skill, "none"]):
                rows.append({VIDEO_COLUMN: f"{skill}{i}", "video_frame": frame, LABEL_COLUMN: label})
    return pd.DataFrame(rows)


def test_video_table_has_one_skill_per_video(many_videos):
    videos = video_table(many_videos)
    assert len(videos) == 60
    assert videos["pl3"] == "pl"
    assert videos.value_counts().to_dict() == {"pl": 20, "fl": 20, "bl": 20}


def test_video_table_labels_skill_free_videos_none(many_videos):
    extra = pd.DataFrame({VIDEO_COLUMN: ["x1", "x1"], "video_frame": [0, 1], LABEL_COLUMN: "none"})
    videos = video_table(pd.concat([many_videos, extra], ignore_index=True))
    assert videos["x1"] == "none"


def test_no_video_is_shared_between_sets(many_videos):
    train, val, test = split_by_video(many_videos, seed=0)
    names = [set(part[VIDEO_COLUMN]) for part in (train, val, test)]
    assert not names[0] & names[1]
    assert not names[0] & names[2]
    assert not names[1] & names[2]


def test_every_frame_lands_in_exactly_one_set(many_videos):
    train, val, test = split_by_video(many_videos, seed=0)
    assert len(train) + len(val) + len(test) == len(many_videos)
    assert sorted(np.concatenate([train.index, val.index, test.index])) == list(many_videos.index)


def test_split_is_stratified_70_15_15(many_videos):
    train, val, test = split_by_video(many_videos, seed=0)
    # 20 videos per skill: about 14 / 3 / 3 each, give or take one for rounding
    for part, expected in [(train, 14), (val, 3), (test, 3)]:
        counts = video_table(part).value_counts()
        assert set(counts.index) == {"pl", "fl", "bl"}
        assert all(abs(count - expected) <= 1 for count in counts)


def test_leaky_reshuffle_never_touches_test_frames(many_videos):
    train, val, test = split_by_video(many_videos, seed=0)
    leaky_train, leaky_val = reshuffle_by_frame(train, val, seed=0)
    assert len(leaky_train) == len(train) and len(leaky_val) == len(val)
    used = set(leaky_train[VIDEO_COLUMN]) | set(leaky_val[VIDEO_COLUMN])
    assert not used & set(test[VIDEO_COLUMN])
    assert set(leaky_train[VIDEO_COLUMN]) & set(leaky_val[VIDEO_COLUMN])  # it does leak


def test_same_seed_gives_same_split(many_videos):
    first = split_by_video(many_videos, seed=7)
    second = split_by_video(many_videos, seed=7)
    assert all(a.equals(b) for a, b in zip(first, second))


def test_different_seed_gives_different_split(many_videos):
    first = split_by_video(many_videos, seed=1)[2]
    second = split_by_video(many_videos, seed=2)[2]
    assert set(first[VIDEO_COLUMN]) != set(second[VIDEO_COLUMN])


@pytest.mark.skipif(not load_config().raw_csv.exists(), reason="dataset not downloaded")
def test_real_dataset_split():
    df = load_raw()
    train, val, test = split_by_video(df, load_config().seed)
    assert [part[VIDEO_COLUMN].nunique() for part in (train, val, test)] == [571, 122, 123]
    assert all(part[LABEL_COLUMN].nunique() == 10 for part in (train, val, test))
    # every skill has the same number of videos in val and test, give or take one
    val_videos = video_table(val).value_counts()
    test_videos = video_table(test).value_counts()
    assert (val_videos - test_videos).abs().max() <= 1
    # frame shares still differ a little because videos differ in length
    balance = class_balance(train, val, test)
    assert (balance.max(axis=1) - balance.min(axis=1)).max() < 0.05
