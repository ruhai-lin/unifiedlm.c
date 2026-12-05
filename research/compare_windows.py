"""Paired comparisons of eval_posthoc results on the same validation windows: mean difference and a 95% bootstrap
confidence interval over windows.

  python research/compare_windows.py <a.json> <setting_a> <b.json> <setting_b>
  python research/compare_windows.py --table <run1.json> <run2.json> ...   (sparse settings against dense within
         each run, then dense and each shared sparse setting between consecutive runs)
"""
import json
import sys

import numpy as np


def paired(a, b, n=10000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    assert d.ndim == 1, "different window sets"
    boot = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return d.mean(), lo, hi


def fmt(m, lo, hi):
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def table(paths):
    runs = [(p, json.load(open(p))) for p in paths]
    for p, r in runs:
        print(f"{p}: dense {r['dense']['loss']:.4f} over {len(r['dense']['per_window'])} windows")
        for s in r:
            if s != "dense":
                print(f"    {s:12s} - dense {fmt(*paired(r[s]['per_window'], r['dense']['per_window']))}")
    for (pa, a), (pb, b) in zip(runs, runs[1:]):
        print(f"{pb} - {pa}:")
        for s in a:
            if s in b:
                print(f"    {s:12s} {fmt(*paired(b[s]['per_window'], a[s]['per_window']))}")


if __name__ == "__main__":
    if sys.argv[1] == "--table":
        table(sys.argv[2:])
    else:
        a = json.load(open(sys.argv[1]))[sys.argv[2]]["per_window"]
        b = json.load(open(sys.argv[3]))[sys.argv[4]]["per_window"]
        print(f"{sys.argv[2]} - {sys.argv[4]}: {fmt(*paired(a, b))} over {len(a)} windows")
