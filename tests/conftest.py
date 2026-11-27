import numpy as np
import pandas as pd
import pytest

from calisthenicsai.data.schema import FRAME_COLUMN, KEYPOINT_COLUMNS, LABEL_COLUMN, VIDEO_COLUMN


@pytest.fixture
def tiny_df() -> pd.DataFrame:
    """Six frames across two videos with valid values."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((6, len(KEYPOINT_COLUMNS))), columns=KEYPOINT_COLUMNS)
    df[VIDEO_COLUMN] = ["pl1", "pl1", "pl1", "fl2", "fl2", "fl2"]
    df[FRAME_COLUMN] = [0, 1, 2, 0, 1, 2]
    df[LABEL_COLUMN] = ["none", "pl", "pl", "fl", "fl", "none"]
    return df
