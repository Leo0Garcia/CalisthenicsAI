"""The layout of the keypoints dataset: joints, columns and class labels."""

from __future__ import annotations

# Joint order as it appears in the CSV. The first 17 follow the COCO keypoint
# order, which is what most off-the-shelf pose models output.
JOINTS: list[str] = [
    "Nose", "LEye", "REye", "LEar", "REar",
    "LShoulder", "RShoulder", "LElbow", "RElbow", "LWrist", "RWrist",
    "LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle",
    "UpperNeck", "HeadTop",
    "LBigToe", "LSmallToe", "LHeel", "RBigToe", "RSmallToe", "RHeel",
]  # fmt: skip

COCO17: list[str] = JOINTS[:17]

# Each joint has an x, a y and a confidence column, e.g. NoseX, NoseY, NoseC.
CHANNELS: tuple[str, str, str] = ("X", "Y", "C")
KEYPOINT_COLUMNS: list[str] = [f"{j}{c}" for j in JOINTS for c in CHANNELS]

VIDEO_COLUMN = "video_name"
FRAME_COLUMN = "video_frame"
LABEL_COLUMN = "skill_id"
META_COLUMNS: list[str] = [VIDEO_COLUMN, FRAME_COLUMN, LABEL_COLUMN]

SKILLS: dict[str, str] = {
    "bl": "back lever",
    "fl": "front lever",
    "flag": "human flag",
    "ic": "iron cross",
    "mal": "maltese",
    "oafl": "one-arm front lever",
    "oahs": "one-arm handstand",
    "pl": "planche",
    "vsit": "V-sit",
    "none": "no skill",
}

# Bones to draw when plotting a skeleton.
EDGES: list[tuple[str, str]] = [
    ("HeadTop", "UpperNeck"),
    ("UpperNeck", "LShoulder"), ("UpperNeck", "RShoulder"),
    ("LShoulder", "LElbow"), ("LElbow", "LWrist"),
    ("RShoulder", "RElbow"), ("RElbow", "RWrist"),
    ("LShoulder", "LHip"), ("RShoulder", "RHip"), ("LHip", "RHip"),
    ("LHip", "LKnee"), ("LKnee", "LAnkle"),
    ("RHip", "RKnee"), ("RKnee", "RAnkle"),
    ("LAnkle", "LHeel"), ("LAnkle", "LBigToe"),
    ("RAnkle", "RHeel"), ("RAnkle", "RBigToe"),
]  # fmt: skip


def joint_index(name: str) -> int:
    """Position of a joint along the joint axis of a keypoint array."""
    return JOINTS.index(name)
