"""Split the frames into train, validation and test sets without leakage between them."""
from sklearn.model_selection import GroupShuffleSplit
from calisthenicsai.data.load import load_raw
from calisthenicsai.config import load_config


def split_by_video(df, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    train_idx, rest_idx = next(splitter.split(df, groups=df.video_name))
    train = df.iloc[train_idx]
    rest = df.iloc[rest_idx]

    splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(splitter2.split(rest, groups=rest.video_name))
    val = rest.iloc[val_idx]
    test = rest.iloc[test_idx]
    return train, val, test

if __name__ == "__main__":
    df = load_raw()
    print(df.shape)
    seed = load_config().seed
    train, val, test = split_by_video(df, seed)
    assert not (set(train["video_name"]) & set(val["video_name"])), "train and val share a video"
    assert not (set(train["video_name"]) & set(test["video_name"])), "train and test share a video"
    assert not (set(val["video_name"]) & set(test["video_name"])), "val and test share a video"
    assert train["skill_id"].nunique() == 10
    assert val["skill_id"].nunique() == 10
    assert test["skill_id"].nunique() == 10
    print(train["video_name"].nunique(), val["video_name"].nunique(), test["video_name"].nunique())
    print(len(train), len(val), len(test))

    train2, val2, test2 = split_by_video(df, seed)
    assert (train.equals(train2))
    assert (val.equals(val2))
    assert (test2.equals(test))

    print(train["skill_id"].value_counts(normalize=True).round(3))
    print(val["skill_id"].value_counts(normalize=True).round(3))
    print(test["skill_id"].value_counts(normalize=True).round(3))