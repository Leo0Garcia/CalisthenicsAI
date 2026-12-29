"""Smooth per-frame predictions over time.

The network looks at one frame at a time, so its answer can flicker inside a hold
that lasts several seconds. Averaging its class probabilities over neighbouring
frames of the same video removes most of that flicker.

The window is centred, so it uses frames from just after the current one. That is
fine for a recorded video; a live version would lag by half a window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def smooth_probabilities(
    probabilities: np.ndarray, video_names: np.ndarray, width: int
) -> np.ndarray:
    """Centred moving average over `width` frames, never crossing between videos.

    Rows must be in time order within each video. Near the start and end of a video
    the window shrinks to the frames that exist. The dataset skips some frames, so
    the window counts available frames rather than exact time.
    """
    table = pd.DataFrame(probabilities)
    rolling = table.groupby(np.asarray(video_names), sort=False).rolling(
        width, center=True, min_periods=1
    )
    return rolling.mean().droplevel(0).sort_index().to_numpy()
