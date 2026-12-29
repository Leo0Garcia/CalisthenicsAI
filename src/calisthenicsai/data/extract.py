"""Turn locally filmed clips into a keypoints table in the dataset's layout.

Run with: python -m calisthenicsai.data.extract

Reads a manifest (see data/clips_template.csv), runs a pose model on each clip, and
writes one row per sampled frame to data/processed/own_keypoints.csv. Clips without
confirmed consent are refused before their video is opened.

The pose model finds the 17 COCO joints. The dataset has 8 more (neck, top of the
head, toes and heels), which are written as missing.
"""

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from calisthenicsai.config import ROOT
from calisthenicsai.data.load import validate
from calisthenicsai.data.schema import (
    CHANNELS,
    COCO17,
    FRAME_COLUMN,
    JOINTS,
    KEYPOINT_COLUMNS,
    LABEL_COLUMN,
    SKILLS,
    VIDEO_COLUMN,
)

PERSON_COLUMN = "person_id"
ASPECT_COLUMN = "aspect_ratio"
MANIFEST_COLUMNS: list[str] = [
    "video_file",
    PERSON_COLUMN,
    "skill",
    "hold_start_s",
    "hold_end_s",
    "consent_confirmed",
]

DEFAULT_MANIFEST = ROOT / "data/videos/clips.csv"
DEFAULT_OUTPUT = ROOT / "data/processed/own_keypoints.csv"
DEFAULT_MODEL = "yolo26m-pose.pt"

SAMPLE_FPS = 24

# The lowest non-zero confidence in the dataset is 0.05, so weaker joints are
# treated as missing here too.
MIN_CONFIDENCE = 0.05

# Overlap (IoU) needed to call boxes in neighbouring frames the same person.
MIN_OVERLAP = 0.3

# How far past the end of the video a hold may finish before it counts as a typo.
END_TOLERANCE_S = 0.5

INSTALL_MESSAGE = "Pose extraction needs ultralytics and opencv. Run: uv sync --group pose"


@dataclass(frozen=True)
class Clip:
    video: Path
    person_id: str
    skill: str
    hold_start: float  # seconds from the start of the video
    hold_end: float

    @property
    def name(self) -> str:
        """Name used in the table. The prefix avoids clashes with dataset names like pl86."""
        return f"own_{self.video.stem}"


@dataclass(frozen=True)
class Detections:
    """Everyone the pose model found in one frame. All x and y are normalised to 0-1."""

    boxes: np.ndarray  # (people, 4): left, top, right, bottom
    keypoints: np.ndarray  # (people, 17, 3): x, y, confidence


# Manifest


def split_by_consent(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(allowed, refused) rows. Anything other than a clear "yes" is refused."""
    missing = [c for c in MANIFEST_COLUMNS if c not in manifest.columns]
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")
    confirmed = (
        manifest["consent_confirmed"].fillna("").astype(str).str.strip().str.lower().eq("yes")
    )
    return manifest[confirmed], manifest[~confirmed]


def _seconds(value: object, column: str, video: str) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = math.nan
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{video}: {column} must be a number of seconds, got {value!r}")
    return seconds


def parse_clips(rows: pd.DataFrame, folder: Path) -> list[Clip]:
    """Check each manifest row and turn it into a Clip. Video paths are relative to folder."""
    clips = []
    for row in rows.to_dict("records"):
        video = str(row["video_file"]).strip()
        person, skill = str(row[PERSON_COLUMN]).strip(), str(row["skill"]).strip()
        # A fixed pattern keeps real names out of the table.
        if not re.fullmatch(r"p\d+", person):
            raise ValueError(f"{video}: person_id must be a code like p01, got {person!r}")
        if skill not in SKILLS:
            raise ValueError(f"{video}: unknown skill {skill!r}. Use one of {sorted(SKILLS)}")

        if skill == "none":  # nothing to time: every frame is "none"
            start, end = 0.0, math.inf
        else:
            start = _seconds(row["hold_start_s"], "hold_start_s", video)
            end = _seconds(row["hold_end_s"], "hold_end_s", video)
            if end <= start:
                raise ValueError(f"{video}: the hold must end after it starts")
        clips.append(Clip(folder / video, person, skill, start, end))

    names = [clip.name for clip in clips]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"Each clip needs its own file name. Repeated: {repeated}")
    return clips


# Sampling and the hold


def sample_tick(time: float, fps: float = SAMPLE_FPS) -> int:
    """Position of a moment in time on an even grid of `fps` ticks per second.

    Keeping the first frame that lands on each tick resamples a video of any frame
    rate. It works from timestamps because phones do not record at an even rate.
    """
    return math.floor(time * fps + 0.5)


def hold_mask(times: np.ndarray, clip: Clip) -> np.ndarray:
    """True for the frames inside the hold. Raises if the hold does not fit the video."""
    if clip.skill != "none" and clip.hold_end > times[-1] + END_TOLERANCE_S:
        raise ValueError(
            f"{clip.video.name}: the hold ends at {clip.hold_end:g} s "
            f"but the video ends at {times[-1]:.1f} s"
        )
    held = (times >= clip.hold_start) & (times <= clip.hold_end)
    if not held.any():
        raise ValueError(f"{clip.video.name}: no frames fall inside the hold")
    return held


# Choosing the athlete


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box in a with every box in b."""
    a, b = a[:, None], b[None]
    size = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    shared = np.clip(size, 0, None).prod(axis=-1)
    total = _area(a) + _area(b) - shared
    return shared / np.maximum(total, 1e-9)


def _area(boxes: np.ndarray) -> np.ndarray:
    return (boxes[..., 2:] - boxes[..., :2]).prod(axis=-1)


def _find_anchor(boxes: list[np.ndarray], held: np.ndarray) -> tuple[int, int] | None:
    """(frame, person) of the box most likely to be the athlete, or None if nobody is seen."""
    frames = [i for i in np.flatnonzero(held) if len(boxes[i])]
    if not frames:
        return None
    candidates = np.concatenate([boxes[i] for i in frames])
    steadiness = sum(overlap(candidates, boxes[i]).max(axis=1) for i in frames) / held.sum()
    best = int((_area(candidates) * steadiness).argmax())
    owners = [(int(i), person) for i in frames for person in range(len(boxes[i]))]
    return owners[best]


def pick_athlete(boxes: list[np.ndarray], held: np.ndarray) -> list[int | None]:
    """Which person in each frame is the athlete. None where the athlete was not found.

    1. Look only at the frames of the hold. Score every box by its area times how
       well it overlaps a box in every other frame of the hold. The athlete is the
       subject, so they are large, and they are holding still. Someone walking past
       is not still, and someone in the background is not large.
    2. From the best box, step forwards and backwards through the clip. In each
       frame take the box that overlaps the athlete's last known box the most.

    Taking the largest person in each frame separately would be simpler, but it can
    jump to a passer-by for a few frames. When nothing overlaps enough the frame is
    left empty, because a gap is counted but the wrong person would go unnoticed.

    A bystander standing still, close to the camera, can still win step 1.
    """
    chosen: list[int | None] = [None] * len(boxes)
    anchor = _find_anchor(boxes, held)
    if anchor is None:
        return chosen

    start, person = anchor
    chosen[start] = person
    for steps in (range(start + 1, len(boxes)), range(start - 1, -1, -1)):
        last = boxes[start][person]
        for i in steps:
            if not len(boxes[i]):
                continue
            overlaps = overlap(last[None], boxes[i])[0]
            if overlaps.max() >= MIN_OVERLAP:
                chosen[i] = int(overlaps.argmax())
                last = boxes[i][chosen[i]]
    return chosen


# Conversion to the dataset layout


def to_dataset_joints(coco: np.ndarray) -> np.ndarray:
    """(frames, 17, 3) COCO joints to (frames, 25, 3) in the dataset's joint order.

    Joints the pose model does not provide, was not confident about, or placed
    outside the picture are x = y = confidence = 0, as in the dataset.
    """
    out = np.zeros((len(coco), len(JOINTS), len(CHANNELS)), dtype=np.float32)
    xy, confidence = coco[..., :2], coco[..., 2]
    found = (confidence >= MIN_CONFIDENCE) & ((xy >= 0) & (xy <= 1)).all(axis=-1)
    # The first 17 dataset joints are the COCO joints in the same order.
    out[:, : len(COCO17)] = np.where(found[..., None], coco, 0.0)
    return out


def build_table(
    clip: Clip, times: np.ndarray, detections: list[Detections], aspect_ratio: float
) -> pd.DataFrame:
    """One row per sampled frame: the dataset's columns plus person_id and aspect_ratio.

    Frames where the athlete was not found keep their row, with every joint missing.
    Dropping them would hide the pose model's failures from the results.
    """
    held = hold_mask(times, clip)
    athlete = pick_athlete([d.boxes for d in detections], held)

    coco = np.zeros((len(times), len(COCO17), len(CHANNELS)), dtype=np.float32)
    for i, person in enumerate(athlete):
        if person is not None:
            coco[i] = detections[i].keypoints[person]

    df = pd.DataFrame(to_dataset_joints(coco).reshape(len(times), -1), columns=KEYPOINT_COLUMNS)
    return df.assign(
        **{
            VIDEO_COLUMN: clip.name,
            FRAME_COLUMN: [sample_tick(t) for t in times],
            LABEL_COLUMN: np.where(held, clip.skill, "none"),
            PERSON_COLUMN: clip.person_id,
            ASPECT_COLUMN: aspect_ratio,
        }
    )


# Video and pose model


def sampled_frames(path: Path) -> Iterator[tuple[float, np.ndarray]]:
    """(time in seconds, image) for frames sampled at SAMPLE_FPS, turned the right way up."""
    try:
        import cv2
    except ImportError as error:
        raise SystemExit(INSTALL_MESSAGE) from error

    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not video.isOpened():
        raise ValueError(f"Cannot open {path}")
    # Phones store portrait video sideways with a note saying how to turn it.
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    try:
        last_tick = -1
        while video.grab():
            time = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            tick = sample_tick(time)
            if tick <= last_tick:
                continue
            ok, image = video.retrieve()
            if ok:
                last_tick = tick
                yield time, image
    finally:
        video.release()


def load_pose_model(name: str):
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit(INSTALL_MESSAGE) from error
    return YOLO(name)


def default_device() -> str:
    """Apple GPU when there is one. Ultralytics does not choose it by itself."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def detect(model, image: np.ndarray, device: str) -> Detections:
    """Run the pose model on one image."""
    result = model.predict(image, device=device, verbose=False)[0].cpu().numpy()
    keypoints = np.concatenate([result.keypoints.xyn, result.keypoints.conf[..., None]], axis=2)
    return Detections(result.boxes.xyxyn, keypoints)


def extract_clip(clip: Clip, model, device: str) -> pd.DataFrame:
    times, detections, aspect_ratio = [], [], 0.0
    for time, image in sampled_frames(clip.video):
        # Measured on the turned image, so a portrait clip gives a value below 1.
        aspect_ratio = image.shape[1] / image.shape[0]
        times.append(time)
        detections.append(detect(model, image, device))
    if not times:
        raise ValueError(f"No frames could be read from {clip.video}")

    df = build_table(clip, np.array(times), detections, aspect_ratio)
    empty = (df[[f"{joint}C" for joint in COCO17]] == 0).all(axis=1).sum()
    crowded = sum(len(d.boxes) > 1 for d in detections)
    print(
        f"{clip.name}: {len(df)} frames, athlete not found in {empty}, "
        f"more than one person in {crowded}"
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ultralytics pose model")
    parser.add_argument("--device", help='"mps", "cpu" or a GPU number')
    args = parser.parse_args()

    if not args.manifest.exists():
        parser.error(f"{args.manifest} not found. Copy data/clips_template.csv there and edit it")
    allowed, refused = split_by_consent(pd.read_csv(args.manifest, dtype=str))
    for video in refused["video_file"]:
        print(f"Refused {video}: consent is not confirmed")
    clips = parse_clips(allowed, args.manifest.parent)
    if not clips:
        parser.error("no clips with confirmed consent")
    absent = [str(clip.video) for clip in clips if not clip.video.exists()]
    if absent:
        parser.error(f"video files not found: {absent}")

    model = load_pose_model(args.model)
    device = args.device or default_device()
    df = pd.concat([extract_clip(clip, model, device) for clip in clips], ignore_index=True)
    validate(df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} frames from {len(clips)} clips to {args.output}")


if __name__ == "__main__":
    main()
