"""Gộp flow thành "cửa sổ hành vi" theo host.

Mỗi cửa sổ là một cặp (host, phút). Ta tạo hai góc nhìn:
  * src-view: host là IP nguồn  -> bắt hành vi "toả ra" (scan, brute force, C2).
  * dst-view: host là IP đích   -> bắt hành vi "dồn vào" (DoS/DDoS lên một máy).

Chỉ dùng số đếm và thống kê hành vi; KHÔNG dùng danh tính IP làm đặc trưng,
để mô hình không thể học thuộc "IP 172.16.0.1 là kẻ tấn công".
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _entropy(counts: pd.Series) -> float:
    p = counts.values / counts.values.sum()
    return float(-(p * np.log2(p)).sum())


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "day": df["day"].values,
        "minute": df["minute"].values,
        "src": df["Source IP"].values,
        "dst": df["Destination IP"].values,
        "dport": df["Destination Port"].values,
        "sport": df["Source Port"].values,
        "no_reply": (df["Total Backward Packets"].values == 0).astype(np.float32),
        "short": (df["Total Fwd Packets"].values <= 2).astype(np.float32),
        "log_dur": np.log1p(np.maximum(df["Flow Duration"].values, 0)),
        "log_fwd_bytes": np.log1p(np.maximum(df["Total Length of Fwd Packets"].values, 0)),
        "log_bwd_bytes": np.log1p(np.maximum(df["Total Length of Bwd Packets"].values, 0)),
        "well_known": (df["Destination Port"].values < 1024).astype(np.float32),
    })


def window_features(df: pd.DataFrame, view: str) -> pd.DataFrame:
    """Trả về bảng đặc trưng, index = (day, host, minute)."""
    f = _prepare(df)
    host, peer = ("src", "dst") if view == "src" else ("dst", "src")
    g = f.groupby(["day", host, "minute"], sort=False)
    out = g.agg(
        n_flows=("no_reply", "size"),
        n_peers=(peer, "nunique"),
        n_dports=("dport", "nunique"),
        frac_no_reply=("no_reply", "mean"),
        frac_short=("short", "mean"),
        mean_log_dur=("log_dur", "mean"),
        mean_log_fwd=("log_fwd_bytes", "mean"),
        mean_log_bwd=("log_bwd_bytes", "mean"),
        frac_well_known=("well_known", "mean"),
    )
    # Entropy cổng đích: scan có entropy cao, dịch vụ bình thường thấp
    pc = f.groupby(["day", host, "minute", "dport"], sort=False).size()
    p = pc / pc.groupby(level=[0, 1, 2]).transform("sum")
    out["dport_entropy"] = (-(p * np.log2(p))).groupby(level=[0, 1, 2]).sum()
    for c in ("n_flows", "n_peers", "n_dports"):
        out[c] = np.log1p(out[c])
    out.index.names = ["day", "host", "minute"]
    return out.astype(np.float32)


def window_keys(df: pd.DataFrame, view: str) -> pd.MultiIndex:
    """Khoá cửa sổ của từng flow (để chiếu điểm cửa sổ ngược về flow)."""
    host = df["Source IP"] if view == "src" else df["Destination IP"]
    return pd.MultiIndex.from_arrays([df["day"].values, host.values, df["minute"].values],
                                     names=["day", "host", "minute"])


def window_labels(df: pd.DataFrame, view: str) -> pd.Series:
    """Nhãn cửa sổ: 1 nếu có ít nhất một flow tấn công. Chỉ dùng để ĐÁNH GIÁ."""
    host = "Source IP" if view == "src" else "Destination IP"
    return df.groupby(["day", host, "minute"], sort=False)["y"].max().rename_axis(
        ["day", "host", "minute"])
