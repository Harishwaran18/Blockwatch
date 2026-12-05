import numpy as np
import pytest

from blockwatch.metrics import (
    average_precision,
    confusion_matrix,
    expected_calibration_error,
    operating_point,
    roc_auc,
    threshold_at_fpr,
)


def test_auc_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_ap_and_operating_point():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    assert 0 < average_precision(y, s) <= 1
    op = operating_point(y, s, 0.0)
    assert op["fpr"] == 0.0
    assert op["tpr"] >= 0.5


def test_threshold_at_fpr():
    y = np.array([0] * 100 + [1] * 100)
    s = np.concatenate([np.linspace(0, 0.5, 100), np.linspace(0.6, 1.0, 100)])
    threshold_at_fpr(y, s, 0.01)
    op = operating_point(y, s, 0.01)
    assert op["fpr"] <= 0.01 + 1e-9
    assert op["tpr"] > 0.9


def test_confusion_matrix():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1])
    assert confusion_matrix(y, s, 0.5) == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}


def test_ece_perfect_calibration():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p) < 0.05
