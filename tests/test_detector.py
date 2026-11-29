import numpy as np
import pandas as pd

from hbnids.detector import HostBehaviorDetector, RobustScaleThreshold, conformal_pvalues, weighted_quantile


def _windows(n, scale=1.0, seed=0):
    rng = np.random.RandomState(seed)
    idx = pd.MultiIndex.from_arrays([["Mon"] * n, [f"h{i % 20}" for i in range(n)], np.arange(n) // 20],
                                    names=["day", "host", "minute"])
    cols = ["n_flows", "n_peers", "n_dports", "frac_no_reply"]
    return pd.DataFrame(rng.normal(1, 0.2, (n, len(cols))) * scale, index=idx, columns=cols)


def test_detector_ranks_outlier_highest():
    W = _windows(2000)
    det = HostBehaviorDetector(n_estimators=100).fit(W)
    test = W.iloc[:5].copy()
    test.iloc[0] = [8, 8, 8, 1]  # scan-like window
    s = det.score(test)
    assert s.argmax() == 0


def test_conformal_pvalues_bounds():
    p = conformal_pvalues(np.arange(100), np.array([-1, 50, 1000]))
    assert p[0] == 1.0 and abs(p[1] - 51 / 101) < 1e-9 and p[2] == 1 / 101


def test_weighted_quantile_matches_repeat():
    x = np.array([1.0, 2.0, 3.0])
    w = np.array([1, 1, 8])
    assert weighted_quantile(x, 0.5, w) == 3.0
    assert weighted_quantile(x, 0.5) == 2.0


def test_robust_threshold_ignores_attack_contamination():
    rng = np.random.RandomState(0)
    base = rng.normal(0, 1, 5000)
    rst = RobustScaleThreshold(alpha=0.01, lookback=60, min_windows=50).fit(base)
    # 1 phút có 100 cửa sổ; 5% cửa sổ của mỗi phút là tấn công điểm rất cao
    minute = np.repeat(np.arange(120), 100)
    s = rng.normal(0, 1, len(minute))
    s[::20] = 50
    thr = rst.thresholds(s, np.array(["Fri"] * len(s)), minute)
    late = minute >= 61
    assert abs(np.median(thr[late]) - rst.static) < 0.5  # ngưỡng không bị kéo lên 50
