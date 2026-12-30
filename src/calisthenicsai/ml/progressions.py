"""Finds real handstands, L-sits and tucks among the dataset's unlabelled frames.

The dataset names nine finished skills. On the way into them, athletes pass through
tucks, two-arm handstands and L-sits, and those frames are labelled "none". `relabel`
gives the clear ones a family label, so the camera app's network also learns these poses
from real footage. `clear_stage` marks which progression a real frame shows, when that
is obvious from the picture. Everything else comes from the simulated athlete in
athlete.py.
"""

from __future__ import annotations

import numpy as np

from calisthenicsai.data.schema import joint_index
from calisthenicsai.ml.athlete import FAMILY_STAGES
from calisthenicsai.ml.evaluate import CLASSES
from calisthenicsai.ml.features import ASPECT_RATIO, MIN_CONFIDENCE

# "feet" is a planche or maltese position with the feet still on the floor, "seat" an
# L-sit position while still sitting. Neither counts as a skill.
FAMILIES: list[str] = [*CLASSES, "hs", "lsit", "feet", "seat"]


def positions(keypoints: np.ndarray, aspect_ratio: float = ASPECT_RATIO) -> np.ndarray:
    """(frames, 17, 2) joint positions with y up, true proportions, missing as NaN."""
    xy = keypoints[:, :17, :2].astype(float) * [aspect_ratio, -1]
    xy[keypoints[:, :17, 2] < MIN_CONFIDENCE] = np.nan
    return xy


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at b in degrees."""
    u, v = a - b, c - b
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def _unit(v: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _pair(xy: np.ndarray, name: str) -> np.ndarray:
    """Left and right versions of a joint, shape (frames, 2, 2)."""
    return xy[:, [joint_index("L" + name), joint_index("R" + name)]]


def _mean(values: np.ndarray, axis: int = 1) -> np.ndarray:
    """Average that ignores missing values and stays NaN when all are missing."""
    count = (~np.isnan(values)).sum(axis=axis)
    total = np.nansum(values, axis=axis)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def measure(keypoints: np.ndarray, aspect_ratio: float = ASPECT_RATIO) -> dict[str, np.ndarray]:
    """The measurements the rules below are written in. Lengths are in torso lengths."""
    xy = positions(keypoints, aspect_ratio)
    shoulder, elbow, wrist = (_pair(xy, n) for n in ("Shoulder", "Elbow", "Wrist"))
    hip, knee, ankle = (_pair(xy, n) for n in ("Hip", "Knee", "Ankle"))
    chest, pelvis, hands = _mean(shoulder), _mean(hip), _mean(wrist)
    torso = np.linalg.norm(chest - pelvis, axis=-1)
    legs = _unit(ankle - hip)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "torso_up": _unit(chest - pelvis)[:, 1],
            "knee": _angle(hip, knee, ankle),
            "hip": _angle(shoulder, hip, knee),
            "elbow": _angle(shoulder, elbow, wrist),
            "arm_up": _unit(wrist - shoulder)[..., 1],
            "thigh_up": _unit(knee - hip)[..., 1],
            "legs_apart": np.degrees(np.arccos(np.clip((legs[:, 0] * legs[:, 1]).sum(-1), -1, 1))),
            "feet_above_hands": (_mean(ankle)[:, 1] - hands[:, 1]) / torso,
            "feet_above_hips": (ankle[..., 1] - pelvis[:, None, 1]) / torso[:, None],
            "hips_above_hands": (pelvis[:, 1] - hands[:, 1]) / torso,
            "hands_level": np.abs(wrist[:, 0, 1] - wrist[:, 1, 1]) / torso,
        }


def _both(condition: np.ndarray) -> np.ndarray:
    return condition.all(axis=1)


def clear_family(keypoints: np.ndarray, video_family: np.ndarray, slack: float = 0) -> np.ndarray:
    """Family shown by each unlabelled frame, or "" if none is clear.

    `video_family` is the skill the video was collected for, which settles what a lone
    skeleton cannot: whether a tucked horizontal hang is a front or a back lever.
    `slack` loosens every threshold. Frames that only pass the loose version are
    neither clear examples nor clearly "none", so training leaves them out.
    """
    m = measure(keypoints)
    flat = np.abs(m["torso_up"]) < 0.5 + 0.2 * slack
    straight_arms = _both(m["elbow"] > 145 - 25 * slack)
    bent_knees = _both(m["knee"] < 120 + 20 * slack)
    arms_up = _both(m["arm_up"] > 0.5 - 0.3 * slack)
    arms_down = _both(m["arm_up"] < -0.5 + 0.3 * slack)

    out = np.full(len(keypoints), "", dtype=object)
    hanging = flat & straight_arms & bent_knees & arms_up
    for family in ("fl", "bl"):
        out[hanging & (video_family == family)] = family
    # Feet well above the hands rules out crouching with the hands on the floor.
    off_floor = m["feet_above_hands"] > 0.35 - 0.25 * slack
    out[flat & straight_arms & bent_knees & arms_down & off_floor & (video_family == "pl")] = "pl"
    out[
        (m["torso_up"] < -0.75 + 0.2 * slack)
        & _both(m["arm_up"] < -0.75 + 0.2 * slack)
        & _both(m["elbow"] > 140 - 25 * slack)
        & (m["hands_level"] < 0.35 + 0.2 * slack)
        & _both(m["feet_above_hips"] > 0.3 - 0.3 * slack)
    ] = "hs"
    out[
        (m["torso_up"] > 0.7 - 0.2 * slack)
        & arms_down
        & straight_arms
        & (m["hips_above_hands"] > 0.1 - 0.2 * slack)
        & _both(np.abs(m["thigh_up"]) < 0.4 + 0.2 * slack)
        & (m["feet_above_hands"] > 0 - 0.2 * slack)
    ] = "lsit"
    return out


def frames_to_hold(video: np.ndarray, frame: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """How many frames away each frame is from the nearest labelled skill in its video."""
    out = np.full(len(labels), np.inf)
    for name in np.unique(video):
        rows = np.flatnonzero(video == name)
        held = frame[rows][labels[rows] != "none"]
        if len(held):
            out[rows] = np.abs(frame[rows][:, None] - held[None]).min(axis=1)
    return out


def in_position(m: dict[str, np.ndarray]) -> np.ndarray:
    """Body roughly flat with the arms pointing down, as in a planche."""
    return (np.abs(m["torso_up"]) < 0.6) & (_mean(m["arm_up"]) < -0.5)


def feet_are_low(m: dict[str, np.ndarray]) -> np.ndarray:
    """Ankles about level with the hands, or lower."""
    return m["feet_above_hands"] < 0.3


def relabel(
    keypoints: np.ndarray,
    labels: np.ndarray,
    video_family: np.ndarray,
    to_hold: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Labels with handstands, L-sits, tucks and "feet down" added, and a mask of frames
    to train on. `to_hold` comes from `frames_to_hold`.
    """
    new = labels.astype(object).copy()
    unlabelled = labels == "none"
    clear = clear_family(keypoints, video_family)
    loose = clear_family(keypoints, video_family, slack=1)
    new[unlabelled & (clear != "")] = clear[unlabelled & (clear != "")]
    keep = ~(unlabelled & (clear == "") & (loose != ""))
    # Upright with level legs is an L-sit unless the hands are up on a bar or the
    # athlete is sitting down. With an arm hidden there is no telling, so leave it out.
    m = measure(keypoints)
    level = (m["torso_up"] > 0.6) & _both(~(np.abs(m["thigh_up"]) > 0.45))
    keep &= ~(unlabelled & (clear == "") & level & ~_both(m["arm_up"] > 0))
    # In a planche or maltese video, being in position without the skill label and with the
    # feet no higher than the hands means they are on the floor. With the feet higher the
    # athlete is swinging up or down. Those frames are left out, and so are frames right
    # next to a hold, when the feet may be lifting.
    ready = unlabelled & in_position(m) & np.isin(video_family, ["pl", "mal"]) & (clear == "")
    near = np.zeros(len(labels), bool) if to_hold is None else to_hold <= 10
    low = feet_are_low(m)
    new[ready & low] = "feet"
    keep[ready] = (low & ~near)[ready]
    # A one-arm handstand with both hands on the floor is a mislabel or a missed arm.
    keep &= ~((labels == "oahs") & (clear == "hs"))
    return new, keep


def clear_stage(keypoints: np.ndarray, families: np.ndarray) -> np.ndarray:
    """Progression shown by each real frame, or "" when the picture leaves doubt.

    Angles in a picture shrink when a limb points at the camera, so only clear-cut
    values count: legs that look straight and together, or knees that are well bent
    with the hips clearly open or clearly closed.
    """
    m = measure(keypoints)
    hip = _mean(m["hip"])
    straight = _both(m["knee"] > 155)
    bent = _both(m["knee"] < 115)
    out = np.full(len(keypoints), "", dtype=object)
    out[straight & (m["legs_apart"] < 20)] = "full"
    out[straight & (m["legs_apart"] > 50)] = "straddle"
    levers = np.isin(families, ["fl", "bl", "pl", "oafl", "flag"])
    out[levers & (out == "full") & ~(hip > 145)] = ""
    out[levers & bent & (hip < 65)] = "tuck"
    out[levers & bent & (hip > 82) & (hip < 115)] = "advanced tuck"
    out[np.isin(families, ["hs", "lsit"]) & bent] = "tuck"
    for i in np.flatnonzero(out != ""):
        if out[i] not in FAMILY_STAGES.get(families[i], ()):
            out[i] = ""
    return out


def hold_stage(
    stages: np.ndarray, families: np.ndarray, video: np.ndarray, frame: np.ndarray
) -> np.ndarray:
    """Fill in unclear frames from the clear ones in the same hold.

    `clear_stage` needs both legs in view, so on its own it never labels a frame where one
    leg hides the other. A hold with at least 5 clear frames, 90% of them showing the same
    progression, passes that label on to its unclear frames.
    """
    out = stages.copy()
    order = np.lexsort((frame, video))
    v, n, f = video[order], frame[order], families[order]
    new_hold = (v[1:] != v[:-1]) | (f[1:] != f[:-1]) | (n[1:] - n[:-1] > 5)
    for rows in np.split(order, np.flatnonzero(new_hold) + 1):
        names, counts = np.unique(stages[rows][stages[rows] != ""], return_counts=True)
        if counts.sum() >= 5 and counts.max() >= 0.9 * counts.sum():
            unclear = rows[stages[rows] == ""]
            out[unclear] = names[counts.argmax()]
    return out
