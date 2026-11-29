"""python run_experiment.py --data data [--cache data/cic_tl.pkl]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from hbnids.experiment import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--alpha", type=float, default=0.01)
    a = ap.parse_args()
    res = run(a.data, a.alpha, a.cache)
    arr = res.pop("_arrays")
    from hbnids.plots import plot_friday
    plot_friday(arr, Path(__file__).parent / "results" / "figures" / "friday_roc_pr.png")
    out = Path(__file__).parent / "results" / "results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res["friday"], indent=1, ensure_ascii=False))
