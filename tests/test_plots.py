import numpy as np

from calisthenicsai.data.schema import JOINTS
from calisthenicsai.viz.plots import plot_confusion_matrix, plot_history, plot_skeleton


def test_plot_skeleton_skips_low_confidence_joints():
    kp = np.full((len(JOINTS), 3), 0.5, dtype=np.float32)
    kp[:5, 2] = 0.0
    ax = plot_skeleton(kp)
    assert len(ax.collections[0].get_offsets()) == len(JOINTS) - 5


def test_plot_confusion_matrix_saves(tmp_path):
    out = tmp_path / "cm.png"
    plot_confusion_matrix(np.array([[3, 1], [0, 0]]), ["a", "b"], normalise=True, path=out)
    assert out.stat().st_size > 0


def test_plot_history_two_panels(tmp_path):
    fig = plot_history({"train_loss": [1, 0.5], "val_loss": [1, 0.7], "val_f1": [0.2, 0.6]})
    assert len(fig.axes) == 2
