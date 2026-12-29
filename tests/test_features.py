import numpy as np
import pytest

from calisthenicsai.data.schema import JOINTS, joint_index
from calisthenicsai.ml.features import FEATURE_NAMES, angle_features


def make_frame(**joints: tuple[float, float]) -> np.ndarray:
    """One frame, shape (1, 25, 3). Named joints are placed; the rest are missing."""
    frame = np.zeros((1, len(JOINTS), 3), dtype=np.float32)
    for name, (x, y) in joints.items():
        frame[0, joint_index(name)] = (x, y, 1.0)
    return frame


def feature(frame: np.ndarray, name: str, aspect_ratio: float = 1.0) -> float:
    return float(angle_features(frame, aspect_ratio)[0, FEATURE_NAMES.index(name)])


def test_one_column_per_feature_name():
    frames = np.random.default_rng(0).random((4, len(JOINTS), 3)).astype(np.float32)
    assert angle_features(frames).shape == (4, len(FEATURE_NAMES))
    assert len(FEATURE_NAMES) == 26


def test_straight_arm_is_one_and_right_angle_is_half():
    straight = make_frame(LShoulder=(0.2, 0.5), LElbow=(0.4, 0.5), LWrist=(0.6, 0.5))
    bent = make_frame(LShoulder=(0.2, 0.5), LElbow=(0.4, 0.5), LWrist=(0.4, 0.7))
    assert feature(straight, "angle_elbow_l") == pytest.approx(1.0)
    assert feature(bent, "angle_elbow_l") == pytest.approx(0.5)


def test_missing_joint_gives_nan():
    frame = make_frame(LShoulder=(0.2, 0.5), LElbow=(0.4, 0.5))  # no wrist
    assert np.isnan(feature(frame, "angle_elbow_l"))


def test_direction_of_upright_and_inverted_torso():
    upright = make_frame(LShoulder=(0.5, 0.2), RShoulder=(0.5, 0.2), LHip=(0.5, 0.6), RHip=(0.5, 0.6))
    inverted = make_frame(LShoulder=(0.5, 0.6), RShoulder=(0.5, 0.6), LHip=(0.5, 0.2), RHip=(0.5, 0.2))
    assert feature(upright, "torso_up") == pytest.approx(1.0)  # image y grows downwards
    assert feature(inverted, "torso_up") == pytest.approx(-1.0)
    assert feature(upright, "torso_sideways") == pytest.approx(0.0)


def test_torso_uses_one_side_when_the_other_is_missing():
    frame = make_frame(LShoulder=(0.3, 0.5), LHip=(0.6, 0.5))
    assert feature(frame, "torso_sideways") == pytest.approx(1.0)


def test_features_ignore_position_size_and_facing_direction():
    rng = np.random.default_rng(1)
    frame = np.concatenate([rng.random((1, len(JOINTS), 2)), np.ones((1, len(JOINTS), 1))], axis=2)
    base = angle_features(frame, 1.0)

    moved = frame.copy()
    moved[..., :2] = moved[..., :2] * 0.5 + 0.1  # smaller and shifted
    mirrored = frame.copy()
    mirrored[..., 0] = 1 - mirrored[..., 0]  # athlete faces the other way

    assert angle_features(moved, 1.0) == pytest.approx(base, abs=1e-5)
    assert angle_features(mirrored, 1.0) == pytest.approx(base, abs=1e-5)


def test_aspect_ratio_changes_angles():
    frame = make_frame(LShoulder=(0.2, 0.5), LElbow=(0.4, 0.5), LWrist=(0.5, 0.6))
    assert feature(frame, "angle_elbow_l", 1.0) != pytest.approx(feature(frame, "angle_elbow_l", 16 / 9))
