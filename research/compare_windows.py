"""Paired comparison of two eval_posthoc results on the same validation windows: mean difference and a 95%
bootstrap confidence interval over windows.
  python research/compare_windows.py <a.json> <setting_a> <b.json> <setting_b>"""
import json
import sys

import numpy as np

a = np.array(json.load(open(sys.argv[1]))[sys.argv[2]]["per_window"])
b = np.array(json.load(open(sys.argv[3]))[sys.argv[4]]["per_window"])
assert len(a) == len(b), "different window sets"
d = a - b
rng = np.random.default_rng(0)
boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"{sys.argv[2]} - {sys.argv[4]}: {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  over {len(d)} windows")
