"""Các chỉ số đánh giá theo góc nhìn vận hành SOC.

Ngoài ROC-AUC/F1, SOC quan tâm tới:
  * FPR thực tế -> số cảnh báo giả analyst phải xử lý mỗi ngày.
  * Recall ở mức FPR cố định (vd 1%) -> bắt được bao nhiêu tấn công khi
    giới hạn ngân sách cảnh báo giả.
  * Precision@k -> trong k cảnh báo có điểm rủi ro cao nhất (analyst chỉ
    kịp xem k cảnh báo/ca), bao nhiêu là thật.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def recall_at_fpr(y_true, scores, target_fpr: float) -> float:
    """Recall (TPR) lớn nhất đạt được khi FPR <= target_fpr."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = fpr <= target_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def precision_at_k(y_true, scores, k: int) -> float:
    """Tỉ lệ cảnh báo thật trong k mẫu có điểm cao nhất."""
    y_true = np.asarray(y_true)
    k = min(k, len(y_true))
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(y_true[top].mean())


def soc_report(y_true, y_pred, scores, k_list=(100, 1000)) -> dict:
    """Gom các chỉ số phân loại + chỉ số vận hành SOC thành 1 dict."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rep = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "recall@fpr=1%": recall_at_fpr(y_true, scores, 0.01),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    for k in k_list:
        rep[f"precision@{k}"] = precision_at_k(y_true, scores, k)
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in rep.items()}


def threshold_for_fpr(y_true_normal_scores, target_fpr: float) -> float:
    """Ngưỡng điểm sao cho chỉ target_fpr mẫu bình thường vượt ngưỡng.

    Dùng cho mô hình không giám sát: hiệu chỉnh ngưỡng trên tập validation
    chỉ chứa traffic/log bình thường (thứ SOC luôn có sẵn).
    """
    return float(np.quantile(np.asarray(y_true_normal_scores), 1 - target_fpr))
