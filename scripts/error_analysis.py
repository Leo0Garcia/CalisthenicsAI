"""Error analysis: where does the trained network go wrong on the validation set?

Run with: python scripts/error_analysis.py   (after python -m calisthenicsai.ml.train)

Prints five breakdowns of the mistakes and saves a grid of typical ones as skeletons.
Only validation frames are used. The test set is not scored or looked at here.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from calisthenicsai.config import Config, load_config
from calisthenicsai.data.load import keypoint_array, load_raw
from calisthenicsai.data.schema import FRAME_COLUMN, SKILLS, VIDEO_COLUMN
from calisthenicsai.ml.dataset import PoseDataset, make_loader
from calisthenicsai.ml.evaluate import evaluate
from calisthenicsai.ml.features import ASPECT_RATIO, MIN_CONFIDENCE
from calisthenicsai.ml.model import SkillNet
from calisthenicsai.ml.split import split_by_video, video_table
from calisthenicsai.ml.train import predict
from calisthenicsai.viz.plots import plot_skeleton

TOP_CONFUSIONS = 12
FIGURE_ROWS = 8
FIGURE_COLUMNS = 5
NEAR = 10  # frames; "close to a label change" in the start/end comparison

# Bin edges are inclusive on the right: (-1, 4] holds distances 0 to 4.
DISTANCE_BINS = [-1, 4, 9, 19, 39, 79, np.inf]
DISTANCE_NAMES = ["0-4", "5-9", "10-19", "20-39", "40-79", "80+"]
NO_CHANGE = "no change in video"
MISSING_BINS = [-1, 0, 2, 5, 10, 25]
MISSING_NAMES = ["0", "1-2", "3-5", "6-10", "11+"]


def nearest_change(frames: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the nearest label change in one video, and which kind it is.

    Distance is in video frames and is 0 for the two frames either side of a change.
    The kind is "start" for none -> skill and "end" for skill -> none. A video whose
    label never changes gets NaN and "".
    """
    changes = np.flatnonzero(labels[1:] != labels[:-1])
    if len(changes) == 0:
        return np.full(len(frames), np.nan), np.full(len(frames), "")
    last_before, first_after = frames[changes], frames[changes + 1]
    column = frames[:, None]
    distances = np.where(column <= last_before, last_before - column, column - first_after)
    kinds = np.where(labels[changes] == "none", "start", "end")
    return distances.min(axis=1).astype(float), kinds[distances.argmin(axis=1)]


def majority_vote(predicted: pd.Series) -> str:
    """The skill predicted on most frames, ignoring "none". Ties go to the first name."""
    skills = predicted[predicted != "none"]
    return skills.mode().iloc[0] if len(skills) else "none"


def frame_table(cfg: Config) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per validation frame with its prediction, plus the raw keypoints."""
    _train, val, _test = split_by_video(load_raw(), cfg.seed)
    model = SkillNet(cfg.training.hidden_sizes, cfg.training.dropout)
    model.load_state_dict(torch.load(cfg.runs_dir / "skillnet.pt", weights_only=True))
    loader = make_loader(PoseDataset(val), 4096, shuffle=False)
    _loss, y_true, y_pred = predict(model, loader, nn.CrossEntropyLoss())

    keypoints = keypoint_array(val)
    table = pd.DataFrame(
        {
            "video": val[VIDEO_COLUMN].to_numpy(),
            "frame": val[FRAME_COLUMN].to_numpy(),
            "true": y_true,
            "predicted": y_pred,
            "missing": (keypoints[..., 2] < MIN_CONFIDENCE).sum(axis=1),
        }
    )
    table["wrong"] = table["true"] != table["predicted"]
    table["skill"] = table["video"].map(video_table(val))  # the one skill the video shows
    table["distance"], table["change"] = np.nan, ""
    for rows in table.groupby("video").indices.values():
        part = table.iloc[rows]
        distance, change = nearest_change(part["frame"].to_numpy(), part["true"].to_numpy())
        table.loc[rows, "distance"] = distance
        table.loc[rows, "change"] = change
    return table, keypoints


def largest_confusions(table: pd.DataFrame) -> pd.DataFrame:
    """True/predicted pairs by frame count, with how many videos they come from."""
    wrong = table[table["wrong"]]
    pairs = wrong.groupby(["true", "predicted"])
    out = pd.DataFrame({"frames": pairs.size(), "videos": pairs["video"].nunique()})
    totals = table["true"].value_counts()
    out["share_of_true"] = out["frames"] / totals.reindex(out.index, level="true")
    out["share_of_errors"] = out["frames"] / len(wrong)
    out["worst_video_share"] = pairs["video"].agg(lambda v: v.value_counts(normalize=True).iloc[0])
    return out.sort_values("frames", ascending=False)


def error_types(table: pd.DataFrame) -> pd.Series:
    """Split every error into one of four kinds."""
    wrong = table[table["wrong"]]
    kinds = np.select(
        [
            wrong["predicted"] == "none",
            wrong["true"] != "none",
            wrong["predicted"] == wrong["skill"],
        ],
        ["skill -> none", "skill -> other skill", "none -> the video's own skill"],
        default="none -> a skill the video does not show",
    )
    return pd.Series(kinds).value_counts()


def none_errors(table: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    """Skill-versus-none mistakes within each group of frames."""
    skill = table["true"] != "none"
    said_none = table["predicted"] == "none"
    return pd.DataFrame(
        {
            "skill_frames": skill.groupby(by).sum(),
            "called_none": (skill & said_none).groupby(by).sum(),
            "rate": said_none[skill].groupby(by[skill]).mean(),
            "none_frames": (~skill).groupby(by).sum(),
            "called_skill": (~skill & ~said_none).groupby(by).sum(),
            "rate ": (~said_none[~skill]).groupby(by[~skill]).mean(),
        }
    )


def by_missing_joints(table: pd.DataFrame) -> pd.DataFrame:
    """Error rate against missing joints, also with skill and none frames kept apart."""
    group = pd.cut(table["missing"], MISSING_BINS, labels=MISSING_NAMES)
    skill = table["true"] != "none"
    wrong = table["wrong"]
    return pd.DataFrame(
        {
            "frames": wrong.groupby(group, observed=False).size(),
            "errors": wrong.groupby(group, observed=False).sum(),
            "error_rate": wrong.groupby(group, observed=False).mean(),
            "skill_error_rate": wrong[skill].groupby(group[skill], observed=False).mean(),
            "none_error_rate": wrong[~skill].groupby(group[~skill], observed=False).mean(),
        }
    )


def by_video(table: pd.DataFrame) -> pd.DataFrame:
    """Errors per video, worst first."""
    videos = table.groupby("video")
    out = pd.DataFrame(
        {
            "skill": videos["skill"].first(),
            "frames": videos.size(),
            "errors": videos["wrong"].sum(),
            "error_rate": videos["wrong"].mean(),
        }
    )
    wrong = table[table["wrong"]]
    pairs = wrong["true"] + " -> " + wrong["predicted"]
    out["main_mistake"] = pairs.groupby(wrong["video"]).agg(lambda p: p.value_counts().index[0])
    return out.sort_values("errors", ascending=False)


def print_vote(table: pd.DataFrame) -> None:
    """Score a vote over each video, both per video and per frame."""
    votes = table.groupby("video")["predicted"].agg(majority_vote)
    skills = table.groupby("video")["skill"].first()
    has_skill = skills != "none"
    right = votes[has_skill] == skills[has_skill]
    print(f"Videos that show a skill: {has_skill.sum()}, vote correct: {right.sum()}", end=" ")
    print(f"({right.mean():.3f})")
    for video in right.index[~right]:
        print(f"  wrong: {video}  true {skills[video]}, vote {votes[video]}")
    print(f"Videos with no skill: {(~has_skill).sum()}, ", end="")
    print(f"vote still names a skill in {(votes[~has_skill] != 'none').sum()}")

    said_none = table["predicted"] == "none"
    voted = table["predicted"].where(said_none, table["video"].map(votes))
    original = evaluate(table["true"], table["predicted"])
    print(f"Frames as predicted:             {original.summary()}")
    print(f"Skill predictions set to vote:   {evaluate(table['true'], voted).summary()}")

    skill_frames = table["true"] != "none"
    before = (~table["wrong"])[skill_frames].mean()
    after = (voted == table["true"])[skill_frames].mean()
    print(f"Accuracy on true skill frames:   {before:.3f} before the vote, {after:.3f} after")


def fit_to_panel(pose: np.ndarray) -> np.ndarray:
    """Undo the width squash and enlarge the athlete to fill a unit square."""
    pose = pose.copy()
    seen = pose[:, 2] >= MIN_CONFIDENCE
    if not seen.any():
        return pose
    pose[:, 0] *= ASPECT_RATIO
    low, high = pose[seen, :2].min(axis=0), pose[seen, :2].max(axis=0)
    pose[:, :2] = 0.5 + 0.85 * (pose[:, :2] - (low + high) / 2) / max((high - low).max(), 1e-6)
    return pose


def plot_mistakes(
    table: pd.DataFrame, keypoints: np.ndarray, pairs: list[tuple[str, str]], seed: int
) -> plt.Figure:
    """One row per confusion. Each panel is a random frame from a different video."""
    rng = np.random.default_rng(seed)
    size = (2.5 * FIGURE_COLUMNS, 2.8 * len(pairs))
    fig, axes = plt.subplots(len(pairs), FIGURE_COLUMNS, figsize=size, squeeze=False)
    for row, (true, predicted) in zip(axes, pairs):
        mistakes = table[(table["true"] == true) & (table["predicted"] == predicted)]
        videos = rng.permutation(mistakes["video"].unique())
        for col, ax in enumerate(row):
            if col >= len(videos):
                ax.axis("off")
                continue
            i = rng.choice(mistakes.index[mistakes["video"] == videos[col]])
            title = f"true: {SKILLS[true]}\npredicted: {SKILLS[predicted]}"
            plot_skeleton(fit_to_panel(keypoints[i]), ax=ax, title=title)
            ax.set_xlabel(f"{videos[col]}, frame {table['frame'][i]}", fontsize=7)
    fig.tight_layout(h_pad=2.5)
    return fig


def show(title: str, body: pd.DataFrame | pd.Series) -> None:
    print(f"\n{title}\n{body.round(3).to_string()}")


def main() -> None:
    cfg = load_config()
    table, keypoints = frame_table(cfg)
    errors = int(table["wrong"].sum())
    print(f"Validation set: {len(table)} frames, {table['video'].nunique()} videos")
    print(f"Network: {evaluate(table['true'], table['predicted']).summary()}, {errors} errors")

    confusions = largest_confusions(table)
    show("1. Largest confusions", confusions.head(TOP_CONFUSIONS))
    show("Errors by type", error_types(table))

    distance = pd.cut(table["distance"], DISTANCE_BINS, labels=DISTANCE_NAMES)
    distance = distance.cat.add_categories(NO_CHANGE).fillna(NO_CHANGE)
    show(
        "2. Skill versus none, by frames to the nearest label change",
        none_errors(table, distance.astype(object)).reindex([*DISTANCE_NAMES, NO_CHANGE]),
    )
    near = table[table["distance"] < NEAR]
    touching = (table["distance"] < NEAR).sum() / len(table)
    mixed_up = table["wrong"] & ((table["true"] == "none") | (table["predicted"] == "none"))
    print(f"\nFrames within {NEAR} of a change: {touching:.0%} of all frames, ", end="")
    print(f"{(table['distance'][mixed_up] < NEAR).mean():.0%} of skill-versus-none errors")
    show("The same frames, split by start or end of the hold", none_errors(near, near["change"]))

    show("3. Error rate by number of missing joints (of 25)", by_missing_joints(table))

    videos = by_video(table)
    half = int((videos["errors"].cumsum() < errors / 2).sum()) + 1
    frame_share = videos["frames"].head(half).sum() / len(table)
    print(f"\n4. Half of all errors come from {half} of {len(videos)} videos, ", end="")
    print(f"which hold {frame_share:.0%} of the frames")
    print(f"Videos with no errors at all: {(videos['errors'] == 0).sum()}")
    show("Ten worst videos", videos.head(10))

    print("\n5. Majority vote: a video's skill is the one predicted on most of its frames,")
    print("not counting frames predicted as none")
    print_vote(table)

    out = cfg.figures_dir / "network_errors.png"
    fig = plot_mistakes(table, keypoints, list(confusions.index[:FIGURE_ROWS]), cfg.seed)
    fig.savefig(out, dpi=120)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
