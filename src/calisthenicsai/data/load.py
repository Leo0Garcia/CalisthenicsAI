"""Read the keypoints CSV, check it, and expose it as a table or an array.

Run with: python -m calisthenicsai.data.load   (prints a per-class summary)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from calisthenicsai.config import load_config
from calisthenicsai.data.schema import (
    CHANNELS,
    FRAME_COLUMN,
    JOINTS,
    KEYPOINT_COLUMNS,
    LABEL_COLUMN,
    META_COLUMNS,
    SKILLS,
    VIDEO_COLUMN,
)


def validate(df: pd.DataFrame) -> None:
    """Raise ValueError if the table does not match the expected schema."""
    expected = KEYPOINT_COLUMNS + META_COLUMNS
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    unknown = sorted(set(df[LABEL_COLUMN]) - set(SKILLS))
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")

    values = keypoint_array(df)
    if np.isnan(values).any():
        raise ValueError("Keypoint columns contain NaN")
    xy, confidence = values[..., :2], values[..., 2]
    if xy.min() < 0 or xy.max() > 1:
        raise ValueError("Keypoint x/y values fall outside [0, 1]")
    # Confidence is a raw pose-model score. A few hundred values in the real
    # dataset sit slightly above 1, so only negatives are treated as errors.
    if confidence.min() < 0:
        raise ValueError("Negative keypoint confidence")

    if df.duplicated([VIDEO_COLUMN, FRAME_COLUMN]).any():
        raise ValueError("Duplicate (video, frame) rows")


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load the dataset as one row per frame, sorted by video then frame."""
    path = path or load_config().raw_csv
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m calisthenicsai.data.download")
    df = pd.read_csv(path)
    df[KEYPOINT_COLUMNS] = df[KEYPOINT_COLUMNS].astype("float32")
    validate(df)
    return df.sort_values([VIDEO_COLUMN, FRAME_COLUMN]).reset_index(drop=True)


def keypoint_array(df: pd.DataFrame) -> np.ndarray:
    """Keypoints as an array of shape (frames, joints, 3) holding x, y, confidence."""
    flat = df[KEYPOINT_COLUMNS].to_numpy(dtype=np.float32)
    return flat.reshape(len(df), len(JOINTS), len(CHANNELS))


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Frames and videos per class."""
    grouped = df.groupby(LABEL_COLUMN)
    out = pd.DataFrame(
        {
            "skill": pd.Series(SKILLS),
            "frames": grouped.size(),
            "videos": grouped[VIDEO_COLUMN].nunique(),
        }
    )
    out["frame_share"] = (out["frames"] / out["frames"].sum()).round(3)
    return out.sort_values("frames", ascending=False)


if __name__ == "__main__":
    data = load_raw()
    print(summarise(data).to_string())
    print(f"\n{len(data)} frames, {data[VIDEO_COLUMN].nunique()} videos")
