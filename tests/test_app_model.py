import numpy as np
import pytest
import torch

from calisthenicsai.data.schema import joint_index
from calisthenicsai.ml import athlete
from calisthenicsai.ml.app_model import INPUT_SIZE, UNKNOWN, AppNet, Poses, as_dict, fit, predict
from calisthenicsai.ml.athlete import FAMILY_STAGES, FOOT, POSES, STAGES, film, generate
from calisthenicsai.ml.progressions import (
    FAMILIES,
    clear_family,
    clear_stage,
    hold_stage,
    measure,
    relabel,
)


@pytest.fixture(autouse=True)
def no_lost_legs(monkeypatch):
    """These tests measure the poses, so the far leg only goes missing where it is hidden."""
    monkeypatch.setattr(athlete, "LOST_LEG", 0)


def side_view(family: str, stage: str, seed: int = 0) -> np.ndarray:
    """A level, side-on shot with every joint visible."""
    rng = np.random.default_rng(seed)
    for _ in range(200):
        shot = film(POSES[family](rng, stage), rng, around=90, height=5)
        if (shot[:17, 2] > 0).all():
            return shot[None]
    raise AssertionError("no complete shot")


def up_in_picture(shot: np.ndarray, high: str, low: str) -> bool:
    return shot[0, joint_index(high), 1] < shot[0, joint_index(low), 1]


def one_leg_missing(shots: np.ndarray) -> float:
    """Share of shots with one whole leg found and the other one missing."""
    seen = {s: shots[:, [joint_index(s + n) for n in ("Knee", "Ankle")], 2] > 0 for s in "LR"}
    left, right = seen["L"], seen["R"]
    return ((left.all(1) & ~right.any(1)) | (right.all(1) & ~left.any(1))).mean()


def test_a_leg_behind_the_other_one_often_goes_missing():
    rng = np.random.default_rng(0)

    def shots(around: float, height: float) -> np.ndarray:
        bodies = (POSES["pl"](rng, "full") for _ in range(200))
        return np.array([film(body, rng, around=around, height=height) for body in bodies])

    assert one_leg_missing(shots(90, 0)) > 0.2  # side-on, the near leg hides the far one
    assert one_leg_missing(shots(90, 80)) < 0.05  # from above, both are in plain view


def test_a_lost_far_leg_is_missing_or_on_top_of_the_near_one(monkeypatch):
    monkeypatch.setattr(athlete, "LOST_LEG", 1)
    rng = np.random.default_rng(0)
    # From above, the feet of a straddle are far apart unless the far leg is lost.
    shots = np.array([film(POSES["pl"](rng, "straddle"), rng, 90, 80) for _ in range(200)])
    left, right = (shots[:, joint_index(name)] for name in ("LAnkle", "RAnkle"))
    both = (left[:, 2] > 0) & (right[:, 2] > 0)
    assert 0.3 < one_leg_missing(shots) < 0.7
    assert np.abs(left - right)[both, :2].max() < 0.05
    assert both.mean() > 0.3


def test_every_pose_can_be_filmed_from_anywhere():
    keypoints, families, stages = generate(5, np.random.default_rng(0))
    assert keypoints.shape[1:] == (25, 3)
    assert np.isfinite(keypoints).all()
    assert keypoints[..., :2].min() >= 0 and keypoints[..., :2].max() <= 1
    assert set(families) == set(FAMILIES)
    for family, allowed in FAMILY_STAGES.items():
        assert set(stages[families == family]) == set(allowed)


def test_hands_are_on_the_right_side_of_the_body():
    assert up_in_picture(side_view("fl", "full"), "LWrist", "LShoulder")
    assert up_in_picture(side_view("bl", "full"), "LWrist", "LShoulder")
    assert up_in_picture(side_view("pl", "full"), "LShoulder", "LWrist")
    assert up_in_picture(side_view("hs", "full"), "LAnkle", "LWrist")
    assert up_in_picture(side_view("lsit", "full"), "LShoulder", "LHip")


def test_feet_down_and_sitting_touch_the_floor_and_skills_do_not():
    rng = np.random.default_rng(0)
    for _ in range(30):
        assert abs(POSES["feet"](rng, "full").above_floor(*FOOT)) < 0.03
        assert POSES["pl"](rng, "tuck").above_floor(*FOOT) >= 0.045
        assert POSES["lsit"](rng, "full").above_floor(*FOOT) > 0.03
        assert POSES["lsit"](rng, "full").above_floor("Hip") > 0.07
    # The arms cannot always reach, so sitting is checked on average.
    seats = [POSES["seat"](rng, "full").above_floor(*FOOT) for _ in range(100)]
    assert abs(np.median(seats)) < 0.03


def test_position_without_a_label_is_feet_down_only_when_the_feet_are_low():
    labels, video = np.array(["none"]), np.array(["pl"])
    leans = [side_view("feet", "full", seed) for seed in range(20)]
    found = [relabel(shot, labels, video)[0][0] for shot in leans]
    assert set(found) <= {"feet", "none"} and found.count("feet") > 10
    held = [relabel(side_view("pl", "full", seed), labels, video)[0][0] for seed in range(20)]
    assert held.count("feet") < 5
    # Right next to a hold the feet may be lifting, so the frame is not used.
    lean = leans[found.index("feet")]
    assert relabel(lean, labels, video, np.array([50.0]))[1][0]
    assert not relabel(lean, labels, video, np.array([4.0]))[1][0]


def test_front_lever_tucks_upwards_and_back_lever_downwards():
    assert up_in_picture(side_view("fl", "advanced tuck"), "LKnee", "LHip")
    assert up_in_picture(side_view("bl", "advanced tuck"), "LHip", "LKnee")


def test_measured_angles_match_the_pose():
    full, tuck = (measure(side_view("pl", s)) for s in ("full", "tuck"))
    assert full["knee"].min() > 140 and full["hip"].min() > 140
    assert tuck["knee"].max() < 120 and tuck["hip"].max() < 110


def test_clear_poses_are_found_among_unlabelled_frames():
    found = [
        clear_family(side_view("hs", "full", seed), np.array(["oahs"]))[0] for seed in range(20)
    ]
    assert found.count("hs") > 12
    assert set(found) <= {"hs", ""}


def test_stage_is_left_open_when_the_picture_is_unclear():
    shot = side_view("fl", "full")
    shot[0, joint_index("LKnee")] = 0
    shot[0, joint_index("RKnee")] = 0
    assert clear_stage(shot, np.array(["fl"]))[0] == ""


def test_unclear_frames_take_the_stage_of_their_hold():
    clear = ["full"] * 5 + [""]
    mixed = ["full", "tuck"] * 3
    stages = np.array([*clear, *mixed[:5], "", "", "full"], dtype=object)
    families = np.array(["pl"] * 6 + ["fl"] * 6 + ["pl"] * 2)
    video = np.array(["a"] * 6 + ["b"] * 6 + ["c"] * 2)
    filled = hold_stage(stages, families, video, np.arange(14))
    assert list(filled[:6]) == ["full"] * 6
    assert filled[11] == ""  # the clear frames disagree
    assert filled[12] == ""  # too few clear frames


def test_skills_without_progressions_have_no_stage_label():
    poses = Poses.build(side_view("ic", "full"), np.array(["ic"]), np.array(["full"]))
    assert poses.stage[0] == UNKNOWN


def test_training_learns_family_and_stage():
    rng = np.random.default_rng(1)
    plan = [("fl", "full"), ("fl", "tuck"), ("hs", "full")] * 500
    shots = np.array([film(POSES[f](rng, s), rng, around=90, height=5) for f, s in plan])
    poses = Poses.build(shots, *(np.array(c) for c in zip(*plan)))
    model = fit(poses, {}, seed=0)
    family, stage = predict(model, poses.x)
    assert (family == poses.family).float().mean() > 0.95
    assert (stage == poses.stage)[poses.family == FAMILIES.index("fl")].float().mean() > 0.85


def test_exported_weights_reproduce_the_network():
    torch.manual_seed(0)
    model = AppNet().eval()
    exported = as_dict(model)
    assert exported["stages"] == STAGES
    x = np.random.default_rng(0).normal(size=INPUT_SIZE)
    values = x
    for layer in exported["hidden"]:
        values = np.maximum(np.array(layer["weight"]) @ values + np.array(layer["bias"]), 0)
    with torch.no_grad():
        answers = model(torch.tensor(x, dtype=torch.float32))
    for head, answer in zip(("family", "stage"), answers):
        ours = np.array(exported[head]["weight"]) @ values + np.array(exported[head]["bias"])
        assert ours == pytest.approx(answer.numpy(), abs=2e-3)
