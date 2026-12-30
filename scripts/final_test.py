"""Score the finished models on the test set. Meant to be run once, at the very end.

Run with: python scripts/final_test.py

Everything here was fixed before the test set was opened: the features, the network
settings and smoothing window in config.yaml, three training seeds, and the numbers
to report. Nothing should be tuned after reading the output.

The ranges are 95% bootstrap intervals: the test videos are redrawn at random, with
repeats, 2,000 times and re-scored. Whole videos are redrawn, not frames, because
frames of one video rise and fall together.
"""

import numpy as np

from calisthenicsai.config import load_config
from calisthenicsai.data.load import load_raw
from calisthenicsai.data.schema import LABEL_COLUMN, VIDEO_COLUMN
from calisthenicsai.ml.baseline import build_baseline, features_and_labels
from calisthenicsai.ml.dataset import PoseDataset
from calisthenicsai.ml.evaluate import CLASSES, evaluate
from calisthenicsai.ml.smooth import smooth_probabilities
from calisthenicsai.ml.split import split_by_video
from calisthenicsai.ml.train import datasets, fit, predict_probabilities
from calisthenicsai.viz.plots import plot_confusion_matrix

SEEDS = (42, 43, 44)
RESAMPLES = 2000


def macro_f1_from_confusion(confusion: np.ndarray) -> float:
    hits = np.diag(confusion)
    totals = confusion.sum(axis=0) + confusion.sum(axis=1)
    return float(np.divide(2 * hits, totals, out=np.zeros(len(hits)), where=totals > 0).mean())


def main() -> None:
    cfg = load_config()
    train, val, test = split_by_video(load_raw(), cfg.seed)
    y = test[LABEL_COLUMN].to_numpy()
    videos = test[VIDEO_COLUMN].to_numpy()
    names = np.array(CLASSES)

    x_train, y_train = features_and_labels(train)
    baseline = build_baseline(cfg.seed).fit(x_train, y_train)
    assert list(baseline.classes_) == CLASSES
    baseline_probabilities = baseline.predict_proba(features_and_labels(test)[0])

    train_set, val_set = datasets(train, val, cfg.training)
    test_set = PoseDataset(test)
    network_probabilities = [
        predict_probabilities(fit(train_set, val_set, cfg.training, seed).model, test_set)
        for seed in SEEDS
    ]

    def score(probabilities: np.ndarray, smooth: bool):
        if smooth:
            probabilities = smooth_probabilities(probabilities, videos, cfg.smoothing_window)
        predicted = names[probabilities.argmax(axis=1)]
        return predicted, evaluate(y, predicted)

    print(f"Test set: {len(test)} frames from {len(set(videos))} videos\n")
    print(f"Always 'none': {evaluate(y, np.full(len(y), 'none')).summary()}")
    predictions = {}
    for smooth in (False, True):
        tag = "smoothed" if smooth else "each frame alone"
        predictions["baseline", smooth], result = score(baseline_probabilities, smooth)
        print(f"Logistic regression, {tag}: {result.summary()}")
        runs = [score(p, smooth) for p in network_probabilities]
        predictions["network", smooth] = [predicted for predicted, _ in runs]
        accuracy = np.mean([r.accuracy for _, r in runs])
        macro_f1 = np.mean([r.macro_f1 for _, r in runs])
        each = ", ".join(f"{r.macro_f1:.3f}" for _, r in runs)
        print(f"Neural network, {tag}: accuracy {accuracy:.3f}   macro-F1 {macro_f1:.3f} ({each})")

    first = runs[0][1]
    print("\nNeural network, seed 42, smoothed")
    print(first.per_class.round(3).to_string())
    plot_confusion_matrix(
        first.confusion, CLASSES, normalise=True, path=cfg.figures_dir / "test_confusion.png"
    )

    # One confusion matrix per video, so a resample is just a sum of matrices.
    index = {name: i for i, name in enumerate(CLASSES)}
    video_ids = np.unique(videos, return_inverse=True)[1]
    true_ids = np.array([index[label] for label in y])

    def per_video(predicted: np.ndarray) -> np.ndarray:
        out = np.zeros((video_ids.max() + 1, len(CLASSES), len(CLASSES)))
        np.add.at(out, (video_ids, true_ids, [index[label] for label in predicted]), 1)
        return out

    networks = [per_video(p) for p in predictions["network", True]]
    base = per_video(predictions["baseline", True])
    rng = np.random.default_rng(cfg.seed)
    samples = []
    for _ in range(RESAMPLES):
        pick = rng.integers(0, len(base), len(base))
        network = np.mean([macro_f1_from_confusion(n[pick].sum(axis=0)) for n in networks])
        samples.append((network, macro_f1_from_confusion(base[pick].sum(axis=0))))
    network, baseline_f1 = np.array(samples).T
    print("\n95% intervals for smoothed macro-F1")
    for label, values in [
        ("network", network),
        ("baseline", baseline_f1),
        ("network minus baseline", network - baseline_f1),
    ]:
        low, high = np.percentile(values, [2.5, 97.5])
        print(f"  {label}: {low:.3f} to {high:.3f}")


if __name__ == "__main__":
    main()
