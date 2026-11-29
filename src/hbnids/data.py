"""Đọc CIC-IDS2017 bản TrafficLabelling (có IP, cổng, timestamp)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DAYS = {
    "Monday-WorkingHours": "Mon",
    "Tuesday-WorkingHours": "Tue",
    "Wednesday-workingHours": "Wed",
    "Thursday-WorkingHours-Morning-WebAttacks": "Thu",
    "Thursday-WorkingHours-Afternoon-Infilteration": "Thu",
    "Friday-WorkingHours-Morning": "Fri",
    "Friday-WorkingHours-Afternoon-PortScan": "Fri",
    "Friday-WorkingHours-Afternoon-DDos": "Fri",
}
DAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri"]
META = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol",
        "Timestamp", "Label"]


def _minute_of_day(ts: pd.Series) -> np.ndarray:
    """Timestamp trong CIC-IDS2017 ở dạng 12 giờ không có AM/PM.

    Thu thập diễn ra khoảng 8h-17h, nên giờ < 8 được hiểu là buổi chiều (+12).
    """
    t = ts.str.extract(r"\s(\d{1,2}):(\d{2})")
    h = t[0].astype(int).values
    m = t[1].astype(int).values
    h = np.where(h < 8, h + 12, h)
    return h * 60 + m


def load(data_dir: str) -> pd.DataFrame:
    frames = []
    for f, day in DAYS.items():
        df = pd.read_csv(Path(data_dir) / "cic_tl" / f"{f}.pcap_ISCX.csv",
                         skipinitialspace=True, encoding="latin1", low_memory=False)
        df.columns = df.columns.str.strip()
        df = df.dropna(subset=["Timestamp", "Label"])
        df["day"] = day
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop(columns=["Fwd Header Length.1"], errors="ignore")
    df["Label"] = df["Label"].str.replace(r"Web Attack.*?(Brute Force|XSS|Sql Injection)",
                                          r"Web Attack - \1", regex=True)
    feats = [c for c in df.columns if c not in META + ["day"]]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats)
    df["minute"] = _minute_of_day(df["Timestamp"].astype(str))
    df["y"] = (df["Label"] != "BENIGN").astype(np.int8)
    df["Destination Port"] = df["Destination Port"].astype(int)
    return df.reset_index(drop=True)


def flow_feature_columns(df: pd.DataFrame) -> list[str]:
    """Đặc trưng thống kê của flow, KHÔNG gồm IP, cổng, giao thức hay thời gian."""
    drop = set(META) | {"day", "minute", "y"}
    return [c for c in df.columns if c not in drop and df[c].nunique() > 1]
