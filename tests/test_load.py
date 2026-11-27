import numpy as np
import pytest

from calisthenicsai.config import load_config
from calisthenicsai.data.download import sha256_of
from calisthenicsai.data.load import keypoint_array, load_raw, summarise, validate
from calisthenicsai.data.schema import JOINTS, KEYPOINT_COLUMNS, LABEL_COLUMN, VIDEO_COLUMN


def test_validate_accepts_good_table(tiny_df):
    validate(tiny_df)


def test_validate_rejects_missing_column(tiny_df):
    with pytest.raises(ValueError, match="Missing columns"):
        validate(tiny_df.drop(columns=["NoseX"]))


def test_validate_rejects_unknown_label(tiny_df):
    tiny_df.loc[0, LABEL_COLUMN] = "muscle_up"
    with pytest.raises(ValueError, match="Unknown labels"):
        validate(tiny_df)


def test_validate_rejects_nan(tiny_df):
    tiny_df.loc[0, "NoseX"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate(tiny_df)


def test_validate_rejects_out_of_range(tiny_df):
    tiny_df.loc[0, "NoseX"] = 1.5
    with pytest.raises(ValueError, match="outside"):
        validate(tiny_df)


def test_validate_allows_confidence_above_one(tiny_df):
    tiny_df.loc[0, "NoseC"] = 1.05
    validate(tiny_df)


def test_validate_rejects_negative_confidence(tiny_df):
    tiny_df.loc[0, "NoseC"] = -0.1
    with pytest.raises(ValueError, match="confidence"):
        validate(tiny_df)


def test_validate_rejects_duplicate_frames(tiny_df):
    tiny_df.loc[1, "video_frame"] = 0
    with pytest.raises(ValueError, match="Duplicate"):
        validate(tiny_df)


def test_keypoint_array_shape_and_layout(tiny_df):
    arr = keypoint_array(tiny_df)
    assert arr.shape == (6, len(JOINTS), 3)
    assert arr.dtype == np.float32
    # joint 5 is LShoulder; channel 1 is y
    assert arr[2, 5, 1] == pytest.approx(tiny_df.loc[2, "LShoulderY"])


def test_load_raw_round_trip(tiny_df, tmp_path):
    path = tmp_path / "k.csv"
    tiny_df.sample(frac=1, random_state=0).to_csv(path, index=False)
    df = load_raw(path)
    assert list(df[VIDEO_COLUMN]) == ["fl2"] * 3 + ["pl1"] * 3
    assert list(df["video_frame"]) == [0, 1, 2, 0, 1, 2]


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "nope.csv")


def test_summarise_counts(tiny_df):
    s = summarise(tiny_df)
    assert s.loc["pl", "frames"] == 2
    assert s.loc["none", "videos"] == 2


def test_sha256_of(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    assert sha256_of(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.skipif(not load_config().raw_csv.exists(), reason="dataset not downloaded")
def test_real_dataset_matches_expectations():
    df = load_raw()
    assert len(df) == 101_136
    assert df[VIDEO_COLUMN].nunique() == 816
    assert df[LABEL_COLUMN].nunique() == 10
    assert len(df[KEYPOINT_COLUMNS].columns) == 75
