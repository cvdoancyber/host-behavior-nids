"""Thí nghiệm chính: lớp hành vi host so với baseline trên CIC-IDS2017.

Giao thức (không rò rỉ nhãn):
  * Lớp hành vi host (không giám sát) chỉ học trên thứ Hai (toàn traffic
    bình thường). Vì không dùng nhãn, ta đánh giá nó trên cả thứ Ba đến thứ Sáu.
  * Mô hình có giám sát học trên flow thứ Hai đến thứ Năm, test thứ Sáu,
    nơi Bot, PortScan và DDoS chưa từng xuất hiện khi train.
  * Kết hợp (fusion) = min-p có hiệu chỉnh Bonferroni của p-value conformal
    từ lớp có giám sát và lớp host.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from .data import flow_feature_columns, load
from .detector import HostBehaviorDetector, RobustScaleThreshold, conformal_pvalues
from .labels import ambiguous_benign
from .windows import window_features, window_keys, window_labels

SEED = 42
TEST_DAYS = ["Tue", "Wed", "Thu", "Fri"]


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _neglog(p):
    return -np.log10(np.clip(p, 1e-12, 1))


def host_layer(df, alpha, use_self=True):
    """Trả về dict theo view: điểm, p-value tĩnh, ngưỡng động (đã chiếu về flow)."""
    out = {}
    for view in ("src", "dst"):
        W = window_features(df, view)
        day = W.index.get_level_values("day").values
        minute = W.index.get_level_values("minute").values
        mon = np.where(day == "Mon")[0]
        fit_i, cal_i = train_test_split(mon, test_size=0.3, random_state=SEED)
        det = HostBehaviorDetector(use_self=use_self, seed=SEED).fit(W.iloc[fit_i])
        s = det.score(W)
        n_flows = np.expm1(W["n_flows"].values)
        rst = RobustScaleThreshold(alpha=alpha / 2).fit(s[cal_i], weights=n_flows[cal_i])
        thr_dyn = rst.thresholds(s, day, minute)
        p = conformal_pvalues(s[cal_i], s)
        pos = W.index.get_indexer(window_keys(df, view))
        out[view] = {
            "W": W, "score_w": s, "p_w": p, "flag_static_w": s > rst.static,
            "flag_dyn_w": s > thr_dyn, "label_w": window_labels(df, view).reindex(W.index).values,
            "day_w": day, "p": p[pos], "flag_static": (s > rst.static)[pos],
            "flag_dyn": (s > thr_dyn)[pos],
        }
    p = np.minimum(2 * np.minimum(out["src"]["p"], out["dst"]["p"]), 1)
    flag_static = out["src"]["flag_static"] | out["dst"]["flag_static"]
    flag_dyn = out["src"]["flag_dyn"] | out["dst"]["flag_dyn"]
    return out, p, flag_static, flag_dyn


def supervised_layer(df, feats, max_benign=400_000):
    """LightGBM học trên thứ Hai đến thứ Năm; p-value hiệu chỉnh trên benign thứ Năm giữ lại."""
    train_mask = (df["day"] != "Fri").values
    thu_benign = np.where((df["day"] == "Thu").values & (df["y"] == 0).values)[0]
    _, cal_i = train_test_split(thu_benign, test_size=0.2, random_state=SEED)
    tr = np.setdiff1d(np.where(train_mask)[0], cal_i)
    ben = tr[df["y"].values[tr] == 0]
    rng = np.random.RandomState(SEED)
    if len(ben) > max_benign:
        ben = rng.choice(ben, max_benign, replace=False)
    tr = np.concatenate([ben, tr[df["y"].values[tr] == 1]])
    clf = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=SEED,
                         verbose=-1)
    X = df[feats].values
    clf.fit(X[tr], df["y"].values[tr])
    s = clf.predict_proba(X)[:, 1]
    p = conformal_pvalues(s[cal_i], s)
    return s, p, cal_i


def flow_iforest(df, feats):
    """Baseline không giám sát ở mức flow, học trên thứ Hai."""
    mon = np.where((df["day"] == "Mon").values)[0]
    fit_i, cal_i = train_test_split(mon, test_size=0.3, random_state=SEED)
    X = np.sign(df[feats].values) * np.log1p(np.abs(df[feats].values))
    fit_i = np.random.RandomState(SEED).choice(fit_i, min(len(fit_i), 300_000), replace=False)
    m = IsolationForest(n_estimators=300, max_samples=8192, random_state=SEED, n_jobs=-1).fit(X[fit_i])
    s = -m.score_samples(X)
    return s, conformal_pvalues(s[cal_i], s)


# ------------------------------------------------------------------ metrics
def flow_metrics(df, mask_day, score, flag, amb, alpha=0.01):
    y = df["y"].values
    lab = df["Label"].values
    m = mask_day
    ben, ben_clean, att = m & (y == 0), m & (y == 0) & ~amb, m & (y == 1)
    keep = m & ~((y == 0) & amb)
    thr = np.quantile(score[ben_clean], 1 - alpha)
    out = {
        "pr_auc_clean": round(float(average_precision_score(y[keep], score[keep])), 4),
        f"recall@fpr={alpha:.0%}_clean": round(float((score[att] > thr).mean()), 4),
        f"recall_by_attack@fpr={alpha:.0%}_clean": {
            str(c): round(float((score[att & (lab == c)] > thr).mean()), 4)
            for c in sorted(set(lab[att]))},
    }
    if flag is not None:
        # Tải cảnh báo thực tế: gom flow bị gắn cờ sai theo (IP nguồn, phút),
        # vì analyst xử lý theo nhóm chứ không theo từng flow.
        fp = flag & ben_clean
        groups = pd.unique(pd.Series(df["Source IP"].values[fp]).str.cat(
            df["minute"].values[fp].astype(str), sep="@"))
        out.update({
            "false_alert_groups_per_hour": round(len(groups) / 8.5, 1),
            "op_recall": round(float(flag[att].mean()), 4),
            "op_fpr_raw": round(float(flag[ben].mean()), 4),
            "op_fpr_clean": round(float(flag[ben_clean].mean()), 4),
            "op_recall_by_attack": {str(c): round(float(flag[att & (lab == c)].mean()), 4)
                                    for c in sorted(set(lab[att]))},
        })
    return out


def window_alert_load(h, day):
    """Số cửa sổ (host, phút) bị gắn cờ trên dữ liệu bình thường mỗi giờ: tải thực của analyst."""
    out = {}
    for view in ("src", "dst"):
        v = h[view]
        m = (v["day_w"] == day) & (v["label_w"] == 0)
        hours = 8.5
        out[view] = {
            "window_fpr_static": round(float(v["flag_static_w"][m].mean()), 4),
            "window_fpr_adaptive": round(float(v["flag_dyn_w"][m].mean()), 4),
            "benign_alerts_per_hour_adaptive": round(float(v["flag_dyn_w"][m].sum() / hours), 1),
            "window_recall_adaptive": round(float(
                v["flag_dyn_w"][(v["day_w"] == day) & (v["label_w"] == 1)].mean()), 4),
        }
    return out


def run(data_dir: str, alpha: float = 0.01, cache: str | None = None) -> dict:
    if cache and Path(cache).exists():
        df = pd.read_pickle(cache)
    else:
        df = load(data_dir)
        if cache:
            df.to_pickle(cache)
    _log(f"loaded {len(df):,} flows")
    feats = flow_feature_columns(df)
    amb = ambiguous_benign(df)
    _log(f"ambiguous benign flows: {int(amb.sum()):,}")

    h, p_host, flag_host_static, flag_host_dyn = host_layer(df, alpha)
    _log("host layer done")
    h_noself, p_host_noself, _, flag_noself_dyn = host_layer(df, alpha, use_self=False)
    _log("host layer (ablation, no self-deviation) done")
    s_sup, p_sup, _ = supervised_layer(df, feats)
    _log("supervised layer done")
    s_if, p_if = flow_iforest(df, feats)
    _log("flow isolation forest done")

    flag_sup = p_sup < alpha / 2  # chia ngân sách alpha cho 2 lớp
    flag_sup_full = p_sup < alpha
    flag_if = p_if < alpha
    p_fuse = np.minimum(2 * np.minimum(p_sup, p_host), 1)
    flag_fuse = flag_sup | flag_host_dyn
    flag_fuse_static = flag_sup | flag_host_static

    res = {"alpha": alpha, "n_flows": int(len(df)), "ambiguous_benign": int(amb.sum()),
           "unsupervised_by_day": {}, "friday": {}}
    for d in TEST_DAYS:
        m = (df["day"] == d).values
        res["unsupervised_by_day"][d] = {
            "FlowIF (baseline)": flow_metrics(df, m, _neglog(p_if), flag_if, amb, alpha),
            "HostBehavior (ours)": flow_metrics(df, m, _neglog(p_host), flag_host_dyn, amb, alpha),
            "HostBehavior static threshold": flow_metrics(df, m, _neglog(p_host), flag_host_static,
                                                          amb, alpha),
            "HostBehavior without self-deviation": flow_metrics(df, m, _neglog(p_host_noself),
                                                                flag_noself_dyn, amb, alpha),
            "window_alert_load": window_alert_load(h, d),
        }
    m = (df["day"] == "Fri").values
    res["friday"] = {
        "LightGBM (baseline, supervised)": flow_metrics(df, m, s_sup, flag_sup_full, amb, alpha),
        "FlowIF (baseline)": flow_metrics(df, m, _neglog(p_if), flag_if, amb, alpha),
        "HostBehavior (ours)": flow_metrics(df, m, _neglog(p_host), flag_host_dyn, amb, alpha),
        "HostBehavior static threshold": flow_metrics(df, m, _neglog(p_host), flag_host_static, amb,
                                                      alpha),
        "Fusion LightGBM + HostBehavior (ours)": flow_metrics(df, m, _neglog(p_fuse), flag_fuse, amb,
                                                              alpha),
        "Fusion, static host threshold": flow_metrics(df, m, _neglog(p_fuse), flag_fuse_static, amb,
                                                      alpha),
    }
    res["_arrays"] = {"day": df["day"].values, "y": df["y"].values, "amb": amb,
                      "scores": {"LightGBM": s_sup, "FlowIF": _neglog(p_if),
                                 "HostBehavior": _neglog(p_host), "Fusion": _neglog(p_fuse)}}
    return res
