"""Split the frames into train, validation and test sets without leakage between them.

Run with: python -m calisthenicsai.ml.split   (prints set sizes and class balance)

Two rules drive this file:

1. Frames from one video are near-duplicates, so a video must sit entirely in one
   set. Splitting frames at random would put copies of test frames in training.
2. Each set should hold the same share of every skill, so the split is stratified
   on each video's skill.
"""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from calisthenicsai.config import load_config
from calisthenicsai.data.load import load_raw
from calisthenicsai.data.schema import LABEL_COLUMN, VIDEO_COLUMN

TRAIN_SHARE = 0.70  # the remaining 30% is halved into validation and test


def video_table(df: pd.DataFrame) -> pd.Series:
    """One row per video: index is the video name, value is the skill it shows.

    Every video contains a single skill plus "none" frames around it. Nine videos
    contain no skill at all and are labelled "none".
    """
    skill_frames = df[df[LABEL_COLUMN] != "none"]
    skills = skill_frames.groupby(VIDEO_COLUMN)[LABEL_COLUMN].first()
    all_videos = df[VIDEO_COLUMN].unique()
    return skills.reindex(all_videos, fill_value="none")


def split_by_video(
    df: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 split of the videos. Returns train, val and test frames."""
    videos = video_table(df)
    train_names, rest_names = train_test_split(
        videos.index, test_size=1 - TRAIN_SHARE, stratify=videos, random_state=seed
    )
    rest = videos.loc[rest_names]
    val_names, test_names = train_test_split(
        rest.index, test_size=0.5, stratify=rest, random_state=seed
    )
    train = df[df[VIDEO_COLUMN].isin(train_names)]
    val = df[df[VIDEO_COLUMN].isin(val_names)]
    test = df[df[VIDEO_COLUMN].isin(test_names)]
    return train, val, test


def split_by_video_unstratified(
    df: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The first version of the split: grouped by video but not stratified.

    Kept for comparison. It left front lever at 2.9% of test frames against 8.3%
    of train frames, which is why `split_by_video` stratifies.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=1 - TRAIN_SHARE, random_state=seed)
    train_idx, rest_idx = next(splitter.split(df, groups=df[VIDEO_COLUMN]))
    train = df.iloc[train_idx]
    rest = df.iloc[rest_idx]

    splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(splitter2.split(rest, groups=rest[VIDEO_COLUMN]))
    return train, rest.iloc[val_idx], rest.iloc[test_idx]


def reshuffle_by_frame(
    train: pd.DataFrame, val: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deliberately leaky split, used only to measure how much leakage inflates scores.

    Pools the training and validation frames and splits the pool at random into sets
    of the same sizes, so frames of one video land on both sides. Test frames are
    never passed in, so the test set stays unseen.
    """
    pool = pd.concat([train, val])
    leaky_train, leaky_val = train_test_split(pool, test_size=len(val), random_state=seed)
    return leaky_train, leaky_val


def class_balance(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Share of frames per class in each set, as a table."""
    sets = {"train": train, "val": val, "test": test}
    return pd.DataFrame(
        {name: part[LABEL_COLUMN].value_counts(normalize=True) for name, part in sets.items()}
    ).round(3)


if __name__ == "__main__":
    data = load_raw()
    seed = load_config().seed
    for title, splitter in [
        ("Stratified by video skill", split_by_video),
        ("Not stratified", split_by_video_unstratified),
    ]:
        parts = splitter(data, seed)
        print(f"\n{title}")
        print("videos:", [part[VIDEO_COLUMN].nunique() for part in parts])
        print("frames:", [len(part) for part in parts])
        print(class_balance(*parts).to_string())
