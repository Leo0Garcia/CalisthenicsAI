"""Turn raw keypoints into model inputs.

Two representations of the same frame:

- `angle_features`: hand-made features for the baseline. Joint angles and the
  direction each body segment points in.
- `normalise_keypoints`: the joint positions themselves, centred and rescaled, for
  the neural network, which learns its own features from them.

Both describe the pose without the things that should not matter: where the athlete
is in the frame and how big they appear.

Only the 17 COCO joints are used. The dataset has 8 more (neck, top of the head and
feet), but most pose models do not output them, and leaving them out costs the
network nothing on validation data. The same model then works on new footage.
"""

from __future__ import annotations

import numpy as np

from calisthenicsai.data.schema import COCO17, joint_index

# A joint the pose model could not find is stored as x = y = confidence = 0. The
# lowest confidence of any found joint in the dataset is 0.05, so this threshold only
# separates found from missing.
MIN_CONFIDENCE = 0.05

# x and y are each scaled to 0-1 by the video's width and height, which squashes
# a wide video. The dataset paper reports 960x540 frames, so x is stretched back
# by 16/9 before any angle is measured.
ASPECT_RATIO = 16 / 9

# Interior angle at the middle joint of each triple.
ANGLES: dict[str, tuple[str, str, str]] = {
    "elbow_l": ("LShoulder", "LElbow", "LWrist"),
    "elbow_r": ("RShoulder", "RElbow", "RWrist"),
    "shoulder_l": ("LElbow", "LShoulder", "LHip"),
    "shoulder_r": ("RElbow", "RShoulder", "RHip"),
    "hip_l": ("LShoulder", "LHip", "LKnee"),
    "hip_r": ("RShoulder", "RHip", "RKnee"),
    "knee_l": ("LHip", "LKnee", "LAnkle"),
    "knee_r": ("RHip", "RKnee", "RAnkle"),
}

# Body segments, each running from the first joint to the second.
SEGMENTS: dict[str, tuple[str, str]] = {
    "upper_arm_l": ("LShoulder", "LElbow"),
    "upper_arm_r": ("RShoulder", "RElbow"),
    "forearm_l": ("LElbow", "LWrist"),
    "forearm_r": ("RElbow", "RWrist"),
    "thigh_l": ("LHip", "LKnee"),
    "thigh_r": ("RHip", "RKnee"),
    "shin_l": ("LKnee", "LAnkle"),
    "shin_r": ("RKnee", "RAnkle"),
}

# Which way the front of the body points. A front lever and a back lever are both a
# straight horizontal body under a bar; the difference is chest up or chest down.
# Shoulders and hips look the same from the side either way, but the face (the
# direction from the ears to the nose) shows which way the front is.

FEATURE_NAMES: list[str] = [f"angle_{name}" for name in ANGLES] + [
    f"{name}_{part}" for name in ["torso", *SEGMENTS, "face"] for part in ("up", "sideways")
]


def _positions(keypoints: np.ndarray, aspect_ratio: float) -> np.ndarray:
    """(frames, joints, 2) positions with y pointing up and missing joints as NaN."""
    xy = keypoints[..., :2].astype(np.float64)
    xy[..., 0] *= aspect_ratio
    xy[..., 1] *= -1  # image y grows downwards; flip so "up" is positive
    xy[keypoints[..., 2] < MIN_CONFIDENCE] = np.nan
    return xy


def _joint(xy: np.ndarray, name: str) -> np.ndarray:
    return xy[:, joint_index(name)]


def _midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Midpoint of two joints. If one is missing, fall back to the other."""
    mid = (a + b) / 2
    mid = np.where(np.isnan(mid), a, mid)
    return np.where(np.isnan(mid), b, mid)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angle at b, scaled so 0 is fully folded and 1 is a straight line."""
    u, v = a - b, c - b
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    return np.arccos(np.clip(cosine, -1, 1)) / np.pi


def _direction(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which way a segment points: (up, sideways).

    up is +1 pointing straight up and -1 straight down. sideways is 0 for vertical
    and 1 for horizontal; it ignores left versus right so the feature is the same
    whichever way the athlete faces the camera.
    """
    vector = end - start
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = vector / np.linalg.norm(vector, axis=1, keepdims=True)
    return unit[:, 1], np.abs(unit[:, 0])


def angle_features(keypoints: np.ndarray, aspect_ratio: float = ASPECT_RATIO) -> np.ndarray:
    """Baseline features, shape (frames, len(FEATURE_NAMES)).

    A feature is NaN when a joint it needs is missing. Filling those gaps is left
    to the model pipeline, so that the fill values are learned from training data
    only.
    """
    xy = _positions(keypoints, aspect_ratio)
    columns = [_angle(*(_joint(xy, j) for j in triple)) for triple in ANGLES.values()]

    shoulders = _midpoint(_joint(xy, "LShoulder"), _joint(xy, "RShoulder"))
    hips = _midpoint(_joint(xy, "LHip"), _joint(xy, "RHip"))
    columns.extend(_direction(hips, shoulders))  # torso, pointing from hips to shoulders
    for start, end in SEGMENTS.values():
        columns.extend(_direction(_joint(xy, start), _joint(xy, end)))

    ears = _midpoint(_joint(xy, "LEar"), _joint(xy, "REar"))
    columns.extend(_direction(ears, _joint(xy, "Nose")))

    return np.stack(columns, axis=1).astype(np.float32)


def normalise_keypoints(
    keypoints: np.ndarray, aspect_ratio: float = ASPECT_RATIO, joints: list[str] = COCO17
) -> np.ndarray:
    """Network inputs from (frames, 25, 3) keypoints. Returns (frames, len(joints), 3).

    For each frame, using only the joints the pose model found:

    1. subtract the average joint position, so the athlete is centred on (0, 0);
    2. divide by the typical distance from that centre, so every athlete is the
       same size.

    Missing joints are placed at (0, 0) with confidence 0. The confidence channel
    is what lets the network tell "missing" apart from "at the centre of the body".
    """
    keypoints = keypoints[:, [joint_index(name) for name in joints]]
    xy = _positions(keypoints, aspect_ratio)
    found = ~np.isnan(xy[..., :1])
    count = np.maximum(found.sum(axis=1, keepdims=True), 1)

    xy = np.where(found, xy, 0.0)
    xy = np.where(found, xy - xy.sum(axis=1, keepdims=True) / count, 0.0)
    size = np.sqrt((xy**2).sum(axis=(1, 2), keepdims=True) / count)
    xy = xy / np.maximum(size, 1e-6)

    confidence = np.where(found, np.clip(keypoints[..., 2:], 0, 1), 0.0)
    return np.concatenate([xy, confidence], axis=2).astype(np.float32)


def mirror(normalised: np.ndarray, joints: list[str] = COCO17) -> np.ndarray:
    """Flip normalised keypoints left to right, as if the video had been mirrored.

    x changes sign, and left and right joints swap places so that "left elbow" is
    still the athlete's left elbow in the mirrored picture.
    """
    # For each joint, the index of the same joint on the other side of the body.
    other = {"L": "R", "R": "L"}
    swap = [joints.index(other[n[0]] + n[1:]) if n[0] in other else joints.index(n) for n in joints]
    flipped = normalised[..., swap, :].copy()
    flipped[..., 0] *= -1
    return flipped
