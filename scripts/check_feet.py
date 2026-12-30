"""How often is a planche position with the feet still down called a planche?

Run with: python scripts/check_feet.py

Uses real frames from the test videos. In planche and maltese videos, frames where the
body is flat, the arms point down and the ankles are no higher than the hands, but the
dataset gives no skill label, show the athlete in position before lifting off. Frames
within 10 of a hold are skipped, since the feet may already be moving.
"""

import numpy as np
import torch

from calisthenicsai.config import load_config
from calisthenicsai.data.load import keypoint_array, load_raw
from calisthenicsai.data.schema import FRAME_COLUMN, LABEL_COLUMN, VIDEO_COLUMN
from calisthenicsai.ml.app_model import AppNet, inputs, predict
from calisthenicsai.ml.progressions import (
    FAMILIES,
    feet_are_low,
    frames_to_hold,
    in_position,
    measure,
)
from calisthenicsai.ml.split import split_by_video, video_table

SKILLS = ["pl", "mal"]


def main() -> None:
    cfg = load_config()
    model = AppNet()
    model.load_state_dict(torch.load(cfg.runs_dir / "appnet.pt"))
    _, _, test = split_by_video(load_raw(), cfg.seed)

    keypoints = keypoint_array(test)
    labels, videos = test[LABEL_COLUMN].to_numpy(), test[VIDEO_COLUMN].to_numpy()
    in_skill_video = test[VIDEO_COLUMN].map(video_table(test)).isin(SKILLS).to_numpy()
    far = frames_to_hold(videos, test[FRAME_COLUMN].to_numpy(), labels) > 10
    m = measure(keypoints)
    feet_down = (labels == "none") & in_skill_video & far & in_position(m) & feet_are_low(m)
    held = np.isin(labels, SKILLS)

    family, _ = predict(model, inputs(keypoints))
    called_skill = np.isin(np.array(FAMILIES)[family.numpy()], SKILLS)
    for name, rows in [("Feet still down", feet_down), ("Held off the floor", held)]:
        print(f"{name}: {rows.sum()} frames from {len(set(videos[rows]))} videos, ", end="")
        print(f"called planche or maltese {called_skill[rows].mean():.1%}")


if __name__ == "__main__":
    main()
