"""Bộ phát hiện bất thường trên cửa sổ hành vi host + ngưỡng tự thích nghi.

Hai thành phần:

1. ``HostBehaviorDetector``: không cần nhãn. Học trên các cửa sổ của một
   ngày "nền" (baseline). Mỗi cửa sổ được mô tả bởi
     - đặc trưng hành vi, chuẩn hoá robust (median/IQR) theo toàn mạng;
     - độ lệch so với lịch sử của CHÍNH host đó (self-deviation): cùng một
       số kết nối có thể bình thường với máy chủ DNS nhưng bất thường với
       máy trạm. Host chưa thấy ở baseline dùng thống kê toàn mạng.
   Điểm bất thường lấy từ Isolation Forest trên vector ghép.

2. ``RobustScaleThreshold``: ngưỡng bám theo thang đo robust của điểm số,
   ``thr = median + k * MAD`` tính trên các cửa sổ của 60 phút liền trước.
   ``k`` được chọn một lần trên baseline sao cho FPR = alpha. Vì median/MAD
   chịu được tới ~50% dữ liệu nhiễm bẩn, kẻ tấn công khó "kéo" ngưỡng lên
   (khác với quantile thông thường), trong khi ngưỡng vẫn theo kịp drift
   của traffic bình thường giữa các ngày/giờ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

SELF_COLS = ["n_flows", "n_peers", "n_dports"]


def _mad(x):
    med = np.median(x)
    return med, 1.4826 * np.median(np.abs(x - med)) + 1e-9


class HostBehaviorDetector:
    def __init__(self, use_self=True, n_estimators=300, seed=42):
        self.use_self = use_self
        self.n_estimators = n_estimators
        self.seed = seed

    # -- fitting ---------------------------------------------------------
    def fit(self, W: pd.DataFrame):
        self.cols = list(W.columns)
        self.med = W.median()
        iqr = W.quantile(0.75) - W.quantile(0.25)
        self.scale = iqr.where(iqr > 1e-6, W.std() + 1e-6)
        if self.use_self:
            hosts = W.index.get_level_values("host")
            g = W[SELF_COLS].groupby(hosts)
            self.host_med = g.median()
            self.host_scale = (g.quantile(0.9) - g.quantile(0.1)).clip(lower=0.5)
            self.host_cnt = g.size()
        X = self._matrix(W)
        self.iforest = IsolationForest(n_estimators=self.n_estimators, max_samples=min(len(X), 8192),
                                       random_state=self.seed, n_jobs=-1).fit(X)
        return self

    def _matrix(self, W: pd.DataFrame) -> np.ndarray:
        Z = ((W[self.cols] - self.med) / self.scale).clip(-50, 50)
        if not self.use_self:
            return Z.values
        hosts = W.index.get_level_values("host")
        known = hosts.isin(self.host_med.index[self.host_cnt.reindex(self.host_med.index) >= 5])
        hm = self.host_med.reindex(hosts).values
        hs = self.host_scale.reindex(hosts).values
        gm = self.med[SELF_COLS].values
        gs = self.scale[SELF_COLS].values
        hm = np.where(known[:, None], hm, gm)
        hs = np.where(known[:, None], hs, gs)
        D = np.clip((W[SELF_COLS].values - hm) / hs, -50, 50)
        return np.hstack([Z.values, D])

    def score(self, W: pd.DataFrame) -> np.ndarray:
        """Điểm càng cao càng bất thường."""
        return -self.iforest.score_samples(self._matrix(W))


class RobustScaleThreshold:
    def __init__(self, alpha=0.01, lookback=60, min_windows=200):
        self.alpha, self.lookback, self.min_windows = alpha, lookback, min_windows

    def fit(self, baseline_scores, weights=None):
        """``weights``: số flow của mỗi cửa sổ. Khi có, FPR được tính theo FLOW
        (một cửa sổ của máy chủ bận có nhiều flow nặng hơn cửa sổ một flow)."""
        baseline_scores = np.asarray(baseline_scores)
        med, mad = _mad(baseline_scores)
        q = weighted_quantile(baseline_scores, 1 - self.alpha, weights)
        self.k = (q - med) / mad
        self.static = q
        self.fallback = (med, mad)
        return self

    def thresholds(self, scores: np.ndarray, day: np.ndarray, minute: np.ndarray) -> np.ndarray:
        """Ngưỡng cho từng cửa sổ, chỉ dùng điểm của các cửa sổ TRƯỚC đó."""
        thr = np.empty(len(scores))
        for d in np.unique(day):
            idx = np.where(day == d)[0]
            order = idx[np.argsort(minute[idx], kind="stable")]
            m_sorted = minute[order]
            s_sorted = scores[order]
            for mm in np.unique(m_sorted):
                lo = np.searchsorted(m_sorted, mm - self.lookback, side="left")
                hi = np.searchsorted(m_sorted, mm, side="left")  # chặt chẽ: chỉ quá khứ
                hist = s_sorted[lo:hi]
                med, mad = _mad(hist) if len(hist) >= self.min_windows else self.fallback
                sel = order[m_sorted == mm]
                thr[sel] = med + self.k * mad
        return thr


def weighted_quantile(x, q, w=None):
    x = np.asarray(x, dtype=float)
    if w is None:
        return float(np.quantile(x, q))
    o = np.argsort(x)
    cw = np.cumsum(np.asarray(w, dtype=float)[o])
    return float(x[o][np.searchsorted(cw, q * cw[-1])])


def conformal_pvalues(cal_scores, scores):
    """p-value conformal: tỉ lệ điểm baseline >= điểm hiện tại."""
    cal = np.sort(np.asarray(cal_scores))
    n_ge = len(cal) - np.searchsorted(cal, scores, side="left")
    return (1 + n_ge) / (len(cal) + 1)
