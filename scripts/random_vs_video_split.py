"""Experiment: how much does a random frame split overstate the baseline?

Run with: python scripts/random_vs_video_split.py

Trains the same baseline twice. Once with frames split at random, so frames from
one video land in both train and validation, and once with whole videos kept
together. The gap between the two scores is the size of the leak.
"""

from calisthenicsai.config import load_config
from calisthenicsai.data.load import load_raw
from calisthenicsai.ml.baseline import run_baseline
from calisthenicsai.ml.split import reshuffle_by_frame, split_by_video


def main() -> None:
    seed = load_config().seed
    train, val, _test = split_by_video(load_raw(), seed)
    _, by_video = run_baseline(train, val, seed)

    _, by_frame = run_baseline(*reshuffle_by_frame(train, val, seed), seed)

    print(f"Split by video (no leak):        {by_video.summary()}")
    print(f"Random frame split (leaks):      {by_frame.summary()}")
    print(f"Macro-F1 overstated by:          {by_frame.macro_f1 - by_video.macro_f1:+.3f}")


if __name__ == "__main__":
    main()
