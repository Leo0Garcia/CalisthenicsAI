"""Play one video from the dataset as an animated skeleton, saved as a GIF.

Run with: python scripts/play_video.py pl86
          python scripts/play_video.py --list pl     (videos whose name starts with "pl")

The title shows the frame number and that frame's label, so you can watch the
label change as the athlete moves into and out of the hold.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from calisthenicsai.config import load_config
from calisthenicsai.data.load import keypoint_array, load_raw
from calisthenicsai.data.schema import (
    EDGES,
    FRAME_COLUMN,
    LABEL_COLUMN,
    SKILLS,
    VIDEO_COLUMN,
    joint_index,
)

MIN_CONFIDENCE = 0.05


def list_videos(df, prefix: str) -> None:
    counts = df.groupby(VIDEO_COLUMN).size()
    for name, frames in counts[counts.index.str.startswith(prefix)].items():
        print(f"{name:10s} {frames:4d} frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", nargs="?", help="video name, e.g. pl86")
    parser.add_argument("--list", metavar="PREFIX", help="list video names starting with PREFIX")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--aspect",
        type=float,
        default=16 / 9,
        help="width / height of the source video. x and y are each scaled to 0-1, "
        "so the true shape depends on this. The paper reports 960x540 frames.",
    )
    args = parser.parse_args()

    df = load_raw()
    if args.list is not None:
        list_videos(df, args.list)
        return
    if not args.video:
        parser.error("give a video name or use --list PREFIX")

    clip = df[df[VIDEO_COLUMN] == args.video]
    if clip.empty:
        raise SystemExit(f"No video called {args.video!r}. Try --list {args.video[:2]}")

    keypoints = keypoint_array(clip)
    labels = clip[LABEL_COLUMN].to_numpy()
    frames = clip[FRAME_COLUMN].to_numpy()
    edges = [(joint_index(a), joint_index(b)) for a, b in EDGES]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)  # image coordinates: y grows downwards
    ax.set_aspect(1 / args.aspect)
    ax.set_xticks([])
    ax.set_yticks([])
    lines = [ax.plot([], [], color="tab:blue", linewidth=2)[0] for _ in edges]
    dots = ax.scatter([], [], s=14, color="tab:red", zorder=3)
    title = ax.set_title("")

    def draw(i: int):
        frame = keypoints[i]
        seen = frame[:, 2] >= MIN_CONFIDENCE
        for line, (a, b) in zip(lines, edges):
            if seen[a] and seen[b]:
                line.set_data(frame[[a, b], 0], frame[[a, b], 1])
            else:
                line.set_data([], [])
        dots.set_offsets(frame[seen, :2])
        title.set_text(f"{args.video}   frame {frames[i]}   label: {SKILLS[labels[i]]}")
        title.set_color("gray" if labels[i] == "none" else "tab:green")
        return [*lines, dots, title]

    out = load_config().figures_dir / "clips" / f"{args.video}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, draw, frames=len(clip), interval=1000 / args.fps)
    animation.save(out, writer=PillowWriter(fps=args.fps))
    print(f"Saved {out}  ({len(clip)} frames)")


if __name__ == "__main__":
    main()
