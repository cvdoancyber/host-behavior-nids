"""Xử lý nhãn mơ hồ của CIC-IDS2017.

Engelen et al. (2021) chỉ ra rằng nhiều flow liên quan tới tấn công trong
CIC-IDS2017 bị gán nhãn BENIGN, ví dụ flow chiều ngược từ máy nạn nhân về
kẻ tấn công, hay flow TCP "đuôi" sau khi kết nối tấn công kết thúc. Một bộ
phát hiện theo host sẽ gắn cờ các flow này và bị tính là cảnh báo giả.

Để đánh giá công bằng, ta đánh dấu flow BENIGN là "mơ hồ" nếu cặp IP
(không phân biệt chiều) của nó cũng xuất hiện trong flow tấn công cùng ngày,
trong vòng ±2 phút. Thêm một quy tắc theo mô tả chính thức của dataset: sau
khi bị xâm nhập (Infiltration, thứ Năm), máy nạn nhân chạy Nmap quét toàn bộ
mạng nội bộ, nhưng các flow quét đó mang nhãn BENIGN. Ta coi flow đi ra từ
máy nạn nhân trong khoảng thời gian Infiltration là mơ hồ. Mọi mô hình (kể cả baseline) đều được báo cáo FPR trên
cả nhãn gốc lẫn khi bỏ các flow mơ hồ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ambiguous_benign(df: pd.DataFrame, slack: int = 2) -> np.ndarray:
    a = df["Source IP"].values.astype(str)
    b = df["Destination IP"].values.astype(str)
    pair = np.where(a < b, np.char.add(np.char.add(a, "|"), b), np.char.add(np.char.add(b, "|"), a))
    key = pd.Series(pair).str.cat(df["day"].values, sep="#")
    att = df["y"].values == 1
    marked = set()
    for k, m in zip(key[att].values, df["minute"].values[att]):
        for d in range(-slack, slack + 1):
            marked.add((k, m + d))
    cand = ~att
    out = np.zeros(len(df), dtype=bool)
    ks, ms = key.values, df["minute"].values
    idx = np.where(cand)[0]
    out[idx] = [(ks[i], ms[i]) in marked for i in idx]

    inf = df["Label"].values == "Infiltration"
    if inf.any():
        victims = set(df["Source IP"].values[inf])
        lo, hi = df["minute"].values[inf].min() - slack, df["minute"].values[inf].max() + slack
        day = df["day"].values[inf][0]
        out |= (~att & (df["day"].values == day) & np.isin(df["Source IP"].values, list(victims))
                & (df["minute"].values >= lo) & (df["minute"].values <= hi))
    return out
