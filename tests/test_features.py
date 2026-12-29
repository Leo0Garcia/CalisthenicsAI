import numpy as np
import pytest

from calisthenicsai.data.schema import COCO17, JOINTS, joint_index
from calisthenicsai.ml.features import (
    FEATURE_NAMES,
    angle_features,
    mirror,
    normalise_keypoints,
)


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
    assert len(FEATURE_NAMES) == 28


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


def test_face_direction_separates_chest_up_from_chest_down():
    facing_up = make_frame(LEar=(0.5, 0.5), REar=(0.5, 0.5), Nose=(0.5, 0.4))
    facing_down = make_frame(LEar=(0.5, 0.5), REar=(0.5, 0.5), Nose=(0.5, 0.6))
    assert feature(facing_up, "face_up") == pytest.approx(1.0)
    assert feature(facing_down, "face_up") == pytest.approx(-1.0)


def full_frame(seed: int = 0) -> np.ndarray:
    xy = np.random.default_rng(seed).random((1, len(JOINTS), 2))
    return np.concatenate([xy, np.ones((1, len(JOINTS), 1))], axis=2)


def test_normalised_pose_is_centred_with_unit_size():
    out = normalise_keypoints(full_frame())
    assert out.shape == (1, len(COCO17), 3)
    assert out[0, :, :2].mean(axis=0) == pytest.approx([0, 0], abs=1e-5)
    assert (out[0, :, :2] ** 2).sum(axis=1).mean() == pytest.approx(1.0, abs=1e-5)


def test_normalised_pose_ignores_position_and_size():
    frame = full_frame()
    moved = frame.copy()
    moved[..., :2] = moved[..., :2] * 0.5 + 0.1
    assert normalise_keypoints(moved) == pytest.approx(normalise_keypoints(frame), abs=1e-5)


def test_missing_joints_are_zero_and_do_not_shift_the_rest():
    frame = full_frame()
    frame[0, 3] = 0.0
    out = normalise_keypoints(frame)
    assert (out[0, 3] == 0).all()
    present = np.delete(out[0], 3, axis=0)
    assert present[:, :2].mean(axis=0) == pytest.approx([0, 0], abs=1e-5)


def test_frame_with_no_joints_has_no_nan():
    assert (normalise_keypoints(np.zeros((1, len(JOINTS), 3))) == 0).all()


def test_mirror_swaps_sides_and_undoes_itself():
    pose = normalise_keypoints(full_frame())
    flipped = mirror(pose)
    left, right = joint_index("LElbow"), joint_index("RElbow")
    assert flipped[0, left, 0] == pytest.approx(-pose[0, right, 0])
    assert flipped[0, left, 1] == pytest.approx(pose[0, right, 1])
    assert mirror(flipped) == pytest.approx(pose)
