"""Experiment: how much does a random frame split overstate the baseline?

Run with: python scripts/random_vs_video_split.py

Trains the same baseline twice. Once with frames split at random, so frames from
one video land in both train and validation, and once with whole videos kept
together. The gap between the two scores is the size of the leak.
"""

from sklearn.model_selection import train_test_split

from calisthenicsai.config import load_config
from calisthenicsai.data.load import load_raw
from calisthenicsai.ml.baseline import run_baseline
from calisthenicsai.ml.split import split_by_video


def main() -> None:
    seed = load_config().seed
    df = load_raw()

    train, val, _test = split_by_video(df, seed)
    _, by_video = run_baseline(train, val, seed)

    random_train, rest = train_test_split(df, test_size=0.3, random_state=seed)
    random_val, _ = train_test_split(rest, test_size=0.5, random_state=seed)
    _, by_frame = run_baseline(random_train, random_val, seed)

    print(f"Split by video (no leak):        {by_video.summary()}")
    print(f"Random frame split (leaks):      {by_frame.summary()}")
    print(f"Macro-F1 overstated by:          {by_frame.macro_f1 - by_video.macro_f1:+.3f}")


if __name__ == "__main__":
    main()
