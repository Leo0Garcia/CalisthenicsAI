"""Save a grid with a few example frames per class, to see what the data looks like.

Run with: python scripts/show_examples.py
"""

import matplotlib.pyplot as plt
import numpy as np

from calisthenicsai.config import load_config
from calisthenicsai.data.load import keypoint_array, load_raw
from calisthenicsai.data.schema import LABEL_COLUMN, SKILLS, VIDEO_COLUMN
from calisthenicsai.viz.plots import plot_skeleton

PER_CLASS = 5


def main() -> None:
    cfg = load_config()
    rng = np.random.default_rng(cfg.seed)
    df = load_raw()
    keypoints = keypoint_array(df)

    fig, axes = plt.subplots(len(SKILLS), PER_CLASS, figsize=(2 * PER_CLASS, 2 * len(SKILLS)))
    for row, (label, name) in enumerate(SKILLS.items()):
        rows = np.flatnonzero(df[LABEL_COLUMN].to_numpy() == label)
        for col, idx in enumerate(rng.choice(rows, size=PER_CLASS, replace=False)):
            title = f"{name}\n{df[VIDEO_COLUMN].iloc[idx]}"
            plot_skeleton(keypoints[idx], ax=axes[row, col], title=title)

    out = cfg.figures_dir / "examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
