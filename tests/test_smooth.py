import numpy as np
import pytest

from calisthenicsai.ml.smooth import smooth_probabilities


def test_single_frame_flicker_is_removed():
    p = np.array([[1, 0], [1, 0], [0, 1], [1, 0], [1, 0]], dtype=float)
    smoothed = smooth_probabilities(p, np.array(["a"] * 5), width=3)
    assert (smoothed.argmax(axis=1) == 0).all()
    assert smoothed.sum(axis=1) == pytest.approx(np.ones(5))


def test_videos_do_not_mix_even_when_interleaved():
    p = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
    smoothed = smooth_probabilities(p, np.array(["b", "a", "b", "a"]), width=5)
    assert smoothed == pytest.approx(p)


def test_width_one_changes_nothing():
    p = np.random.default_rng(0).random((6, 3))
    assert smooth_probabilities(p, np.array(["a"] * 6), width=1) == pytest.approx(p)
