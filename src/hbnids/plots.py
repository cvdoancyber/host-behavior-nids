import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402


def plot_friday(arr, out):
    m = (arr["day"] == "Fri") & ~((arr["y"] == 0) & arr["amb"])
    y = arr["y"][m]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, s in arr["scores"].items():
        fpr, tpr, _ = roc_curve(y, s[m])
        p, r, _ = precision_recall_curve(y, s[m])
        a1.plot(fpr, tpr, label=name, lw=1.6)
        a2.plot(r, p, label=name, lw=1.6)
    a1.axvline(0.01, ls=":", c="grey", lw=0.8)
    a1.set(xscale="log", xlim=(1e-4, 1), xlabel="False positive rate (log)", ylabel="Recall", title="ROC")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    a2.legend(loc="lower left", fontsize=8)
    fig.suptitle("CIC-IDS2017 Friday (Bot, PortScan, DDoS unseen in training)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
