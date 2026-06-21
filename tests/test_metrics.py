"""Metrics & statistics unit tests."""
import numpy as np
import pytest

from pgsec.evaluation.metrics import binary_metrics, threshold_calibrate_youden
from pgsec.evaluation.statistics import (bootstrap_ci, mcnemar_test, paired_bootstrap,
                                          bonferroni_correct, cohen_d)


def test_binary_metrics_known():
    y_true = ["unsafe", "unsafe", "safe", "safe"]
    y_pred = ["unsafe", "safe", "unsafe", "safe"]
    m = binary_metrics(y_true, y_pred)
    assert m["TP"] == 1 and m["FN"] == 1 and m["FP"] == 1 and m["TN"] == 1
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5


def test_youden_calibration_recovers_known_threshold():
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.uniform(0.0, 0.5, 100), rng.uniform(0.5, 1.0, 100)])
    y = ["safe"] * 100 + ["unsafe"] * 100
    t = threshold_calibrate_youden(p, y)
    assert 0.3 <= t <= 0.7


def test_bootstrap_ci_recovers_mean():
    rng = np.random.default_rng(0)
    arr = rng.normal(10.0, 1.0, 200)
    point, lo, hi = bootstrap_ci(arr, n_resamples=1000)
    assert lo <= point <= hi
    assert abs(point - 10.0) < 0.3


def test_mcnemar_balanced():
    # All predictions identical → no significant difference
    y_true = [1] * 100
    y_a = [1] * 100
    y_b = [1] * 100
    _, p = mcnemar_test(y_true, y_a, y_b)
    assert p == 1.0


def test_paired_bootstrap_detects_difference():
    rng = np.random.default_rng(0)
    a = rng.normal(0.8, 0.05, 100)
    b = rng.normal(0.6, 0.05, 100)
    mean, lo, hi, p = paired_bootstrap(a, b, n_resamples=2000)
    assert mean > 0
    assert lo > 0
    assert p < 0.05


def test_bonferroni_correction():
    ps = [0.01, 0.02, 0.03]
    adj, alpha_c = bonferroni_correct(ps, n_comparisons=3, alpha=0.05)
    assert alpha_c == pytest.approx(0.05 / 3)
    assert adj == [0.03, 0.06, 0.09]


def test_cohen_d_known():
    a = np.array([1, 2, 3, 4, 5], dtype=float)
    b = np.array([6, 7, 8, 9, 10], dtype=float)
    d = cohen_d(a, b)
    assert d < -2.0  # large negative effect
