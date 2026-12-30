"""Check the camera app's network on hand-labelled real frames and by camera angle.

Run with: python scripts/check_app_model.py

docs/hand_labels.csv holds real frames from the test videos, labelled by looking at the
skeletons before any prediction was made. Most are frames the dataset calls "none".
Unclear frames were left out, so real use will be harder than this. The camera-angle
table uses the simulated athlete, since the dataset does not record where cameras stood.
"""

import numpy as np
import pandas as pd
import torch

from calisthenicsai.config import ROOT, load_config
from calisthenicsai.data.load import keypoint_array, load_raw
from calisthenicsai.data.schema import FRAME_COLUMN, VIDEO_COLUMN
from calisthenicsai.ml.app_model import UNKNOWN, AppNet, Poses, predict, real_poses
from calisthenicsai.ml.athlete import FAMILY_STAGES, POSES, film
from calisthenicsai.ml.progressions import FAMILIES
from calisthenicsai.ml.split import split_by_video


def right(model: AppNet, poses: Poses) -> tuple[torch.Tensor, torch.Tensor]:
    """Whether each family is right, and whether each labelled stage is right."""
    family, stage = predict(model, poses.x)
    # "Feet on the floor" and "sitting" are both ways of saying that no skill is held.
    none = FAMILIES.index("none")
    for name in ("feet", "seat"):
        family[family == FAMILIES.index(name)] = none
    known = poses.stage != UNKNOWN
    truth = poses.family.clone()
    truth[truth >= FAMILIES.index("feet")] = none
    return family == truth, (stage == poses.stage)[known]


def main() -> None:
    cfg = load_config()
    model = AppNet()
    model.load_state_dict(torch.load(cfg.runs_dir / "appnet.pt"))
    df = load_raw()

    labels = pd.read_csv(ROOT / "docs/hand_labels.csv", keep_default_na=False)
    frames = labels.merge(df, on=[VIDEO_COLUMN, FRAME_COLUMN], how="left", validate="1:1")
    poses = Poses.build(
        keypoint_array(frames), labels["family"].to_numpy(), labels["stage"].to_numpy()
    )
    family, stage = right(model, poses)
    print(f"Hand-labelled frames: family {int(family.sum())} of {len(family)}, ", end="")
    print(f"stage {int(stage.sum())} of {len(stage)}")
    for i in poses.family.unique():
        rows = poses.family == i
        print(f"  {FAMILIES[i]:5s} {int(family[rows].sum())} of {int(rows.sum())}")

    _, val, _ = split_by_video(df, cfg.seed)
    family, _ = right(model, real_poses(val))
    print(f"\nValidation frames: family accuracy {family.float().mean():.3f}")

    print("\nSimulated athlete, by camera direction (90 is side-on)")
    rng = np.random.default_rng(cfg.seed)
    skills = ["fl", "oafl", "bl", "pl", "lsit", "vsit"]
    for around in (90, 60, 30, 0):
        plan = [(f, s) for f in skills for s in FAMILY_STAGES.get(f, ("full",))] * 40
        shots = [film(POSES[f](rng, s), rng, around=around) for f, s in plan]
        built = Poses.build(np.array(shots), *(np.array(c) for c in zip(*plan)))
        family, stage = right(model, built)
        print(f"  {around:2d} degrees: family {family.float().mean():.2f}", end="")
        print(f"   stage {stage.float().mean():.2f}")


if __name__ == "__main__":
    main()
