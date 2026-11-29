import numpy as np

from hbnids.metrics import precision_at_k, recall_at_fpr, soc_report, threshold_for_fpr


def test_precision_at_k_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.9, 0.8])
    assert precision_at_k(y, s, 2) == 1.0
    assert precision_at_k(y, s, 4) == 0.5


def test_recall_at_fpr():
    y = np.array([0] * 100 + [1] * 10)
    s = np.r_[np.linspace(0, 1, 100), np.full(10, 2.0)]
    assert recall_at_fpr(y, s, 0.0) == 1.0
    assert recall_at_fpr(1 - y, s, 0.01) < 0.1


def test_threshold_for_fpr():
    normal = np.arange(1000)
    thr = threshold_for_fpr(normal, 0.01)
    assert abs((normal > thr).mean() - 0.01) < 0.002


def test_soc_report_counts():
    y = [0, 0, 1, 1]
    p = [0, 1, 1, 0]
    r = soc_report(y, p, [0.1, 0.6, 0.9, 0.4], k_list=(2,))
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 1)
    assert r["fpr"] == 0.5
