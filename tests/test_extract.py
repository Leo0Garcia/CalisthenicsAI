import numpy as np
import pandas as pd
import pytest

from calisthenicsai.config import ROOT
from calisthenicsai.data import extract
from calisthenicsai.data.extract import (
    Clip,
    Detections,
    build_table,
    hold_mask,
    overlap,
    parse_clips,
    pick_athlete,
    sample_tick,
    split_by_consent,
    to_dataset_joints,
)
from calisthenicsai.data.load import keypoint_array, load_raw, validate
from calisthenicsai.data.schema import COCO17, JOINTS, joint_index
from calisthenicsai.ml import features

ATHLETE = (0.3, 0.4, 0.7, 0.6)
BACKGROUND = (0.05, 0.4, 0.1, 0.6)


def manifest(**changes) -> pd.DataFrame:
    row = {
        "video_file": "a.mov",
        "person_id": "p01",
        "skill": "fl",
        "hold_start_s": "1",
        "hold_end_s": "2",
        "consent_confirmed": "yes",
    }
    return pd.DataFrame([row | changes])


def make_clip(tmp_path, start: float = 1.0, end: float = 2.0, skill: str = "fl") -> Clip:
    return Clip(tmp_path / "a.mov", "p01", skill, start, end)


def boxes(*people) -> np.ndarray:
    return np.array(people, dtype=np.float32).reshape(-1, 4)


def detections(*people) -> Detections:
    """Each person's joints all sit at the centre of their box, so they can be told apart."""
    found = boxes(*people)
    keypoints = np.ones((len(found), len(COCO17), 3), dtype=np.float32)
    keypoints[..., 0] = (found[:, [0]] + found[:, [2]]) / 2
    keypoints[..., 1] = (found[:, [1]] + found[:, [3]]) / 2
    return Detections(found, keypoints)


@pytest.mark.parametrize("answer", ["no", "", None, "maybe", "y"])
def test_only_a_clear_yes_counts_as_consent(answer):
    allowed, refused = split_by_consent(manifest(consent_confirmed=answer))
    assert allowed.empty
    assert len(refused) == 1


def test_consent_ignores_case_and_spaces():
    allowed, _ = split_by_consent(manifest(consent_confirmed=" Yes "))
    assert len(allowed) == 1


def test_manifest_without_consent_column_is_rejected():
    with pytest.raises(ValueError, match="consent_confirmed"):
        split_by_consent(manifest().drop(columns="consent_confirmed"))


def test_refused_clip_never_reaches_the_pose_model(tmp_path, monkeypatch):
    path = tmp_path / "clips.csv"
    manifest(consent_confirmed="no").to_csv(path, index=False)
    monkeypatch.setattr("sys.argv", ["extract", "--manifest", str(path)])
    monkeypatch.setattr(extract, "load_pose_model", lambda name: pytest.fail("model was loaded"))
    with pytest.raises(SystemExit):
        extract.main()


def test_parse_clips_reads_a_good_row(tmp_path):
    (clip,) = parse_clips(manifest(), tmp_path)
    assert clip == Clip(tmp_path / "a.mov", "p01", "fl", 1.0, 2.0)
    assert clip.name == "own_a"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"person_id": "Sam Smith"}, "person_id"),
        ({"skill": "muscle_up"}, "unknown skill"),
        ({"hold_start_s": "3"}, "end after"),
        ({"hold_end_s": None}, "hold_end_s"),
        ({"hold_start_s": "-1"}, "hold_start_s"),
    ],
)
def test_parse_clips_rejects_bad_rows(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        parse_clips(manifest(**changes), tmp_path)


def test_parse_clips_rejects_repeated_names(tmp_path):
    rows = pd.concat([manifest(), manifest(video_file="a.mp4")])
    with pytest.raises(ValueError, match="own file name"):
        parse_clips(rows, tmp_path)


def test_template_is_valid_and_refused_until_edited(tmp_path):
    template = pd.read_csv(ROOT / "data/clips_template.csv", dtype=str)
    allowed, refused = split_by_consent(template)
    assert allowed.empty
    assert len(parse_clips(refused, tmp_path)) == len(template)


@pytest.mark.parametrize("fps", [24, 25, 29.97, 30, 59.94, 60, 240])
def test_sampling_gives_24_frames_a_second(fps):
    ticks = {sample_tick(i / fps) for i in range(int(fps * 10))}
    assert len(ticks) == pytest.approx(240, abs=1)


def test_sampling_survives_rounded_timestamps():
    ticks = [sample_tick(round(i / 24, 3)) for i in range(240)]
    assert ticks == list(range(240))


def test_hold_mask_covers_only_the_hold(tmp_path):
    times = np.arange(0, 3, 0.5)
    assert hold_mask(times, make_clip(tmp_path)).tolist() == [False, False, True, True, True, False]


def test_hold_past_the_end_of_the_video_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="video ends"):
        hold_mask(np.arange(0, 3, 0.5), make_clip(tmp_path, end=45.0))


def test_overlap_of_known_boxes():
    a = boxes((0, 0, 0.2, 0.2))
    b = boxes((0, 0, 0.2, 0.2), (0.1, 0, 0.3, 0.2), (0.5, 0.5, 0.6, 0.6))
    assert overlap(a, b)[0] == pytest.approx([1, 1 / 3, 0], abs=1e-5)


def test_athlete_is_followed_when_the_order_of_people_changes():
    frames = [boxes(ATHLETE, BACKGROUND), boxes(BACKGROUND, ATHLETE), boxes(ATHLETE, BACKGROUND)]
    assert pick_athlete(frames, np.array([True] * 3)) == [0, 1, 0]


def test_large_passer_by_is_not_picked():
    frames = []
    for i in range(20):
        people = [ATHLETE]
        if 5 <= i < 12:  # crosses in front of the camera, bigger than the athlete
            left = (i - 5) * 0.1
            people.append((left, 0.0, left + 0.3, 1.0))
        frames.append(boxes(*people))
    assert pick_athlete(frames, np.array([True] * 20)) == [0] * 20


def test_larger_person_outside_the_hold_does_not_change_the_choice():
    large = (0.0, 0.0, 0.25, 1.0)
    frames = [boxes(large, ATHLETE)] * 3 + [boxes(ATHLETE)] * 3
    held = np.array([False] * 3 + [True] * 3)
    assert pick_athlete(frames, held) == [1, 1, 1, 0, 0, 0]


def test_lost_athlete_is_left_empty_and_found_again():
    frames = [boxes(ATHLETE), boxes(BACKGROUND), boxes(), boxes(BACKGROUND, ATHLETE)]
    assert pick_athlete(frames, np.array([True] * 4)) == [0, None, None, 1]


def test_nobody_in_the_video():
    assert pick_athlete([boxes(), boxes()], np.array([True, True])) == [None, None]


def test_coco_joints_keep_their_place_and_the_other_eight_are_missing():
    coco = np.random.default_rng(0).uniform(0.1, 0.9, (3, 17, 3)).astype(np.float32)
    out = to_dataset_joints(coco)
    assert out.shape == (3, len(JOINTS), 3)
    assert out[:, joint_index("LWrist")] == pytest.approx(coco[:, 9])
    assert (out[:, 17:] == 0).all()


def test_weak_or_out_of_picture_joints_are_missing():
    coco = np.full((1, 17, 3), 0.5, dtype=np.float32)
    coco[0, 0, 2] = 0.01
    coco[0, 1, 0] = 1.2
    out = to_dataset_joints(coco)
    assert (out[0, :2] == 0).all()
    assert (out[0, 2:17] == 0.5).all()


def test_confidence_cutoff_matches_the_features():
    assert extract.MIN_CONFIDENCE == features.MIN_CONFIDENCE


def test_build_table_matches_the_dataset_layout(tmp_path):
    times = np.arange(72) / 24
    found = [detections(BACKGROUND, ATHLETE)] * 70 + [detections()] * 2
    df = build_table(make_clip(tmp_path), times, found, aspect_ratio=9 / 16)

    validate(df)
    assert list(df["video_frame"]) == list(range(72))
    assert (df["skill_id"] == "fl").sum() == 25  # 1 s to 2 s, both ends included
    assert set(df["person_id"]) == {"p01"}
    assert set(df["aspect_ratio"]) == {9 / 16}
    assert keypoint_array(df)[30, 0] == pytest.approx([0.5, 0.5, 1.0])
    assert (keypoint_array(df)[70:] == 0).all()  # athlete lost: row kept, joints missing

    path = tmp_path / "own.csv"
    df.to_csv(path, index=False)
    assert len(load_raw(path)) == 72


def test_clip_without_a_skill_is_all_none(tmp_path):
    rows = manifest(skill="none", hold_start_s=None, hold_end_s=None)
    (clip,) = parse_clips(rows, tmp_path)
    df = build_table(clip, np.arange(5) / 24, [detections(ATHLETE)] * 5, 16 / 9)
    assert set(df["skill_id"]) == {"none"}
    assert keypoint_array(df)[0, 0] == pytest.approx([0.5, 0.5, 1.0])
