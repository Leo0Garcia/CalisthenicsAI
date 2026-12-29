import numpy as np
import pytest

from calisthenicsai.ml.evaluate import CLASSES, evaluate


def test_perfect_predictions():
    y = np.array(CLASSES)
    result = evaluate(y, y)
    assert result.accuracy == 1.0
    assert result.macro_f1 == 1.0
    assert (result.confusion == np.eye(len(CLASSES))).all()


def test_macro_f1_weighs_classes_equally():
    # 8 planche frames all correct, 2 front lever frames both called planche
    y_true = np.array(["pl"] * 8 + ["fl"] * 2)
    y_pred = np.array(["pl"] * 10)
    result = evaluate(y_true, y_pred)
    assert result.accuracy == pytest.approx(0.8)
    assert result.per_class.loc["pl", "recall"] == 1.0
    assert result.per_class.loc["pl", "precision"] == pytest.approx(0.8)
    assert result.per_class.loc["fl", "f1"] == 0.0
    # confusion matrix: rows are the truth, columns the prediction
    assert result.confusion[CLASSES.index("fl"), CLASSES.index("pl")] == 2
