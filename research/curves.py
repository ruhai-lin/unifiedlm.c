"""
Validation loss against training tokens and against training time for research/train.py runs (metrics.jsonl), with
the loss of each run interpolated at common token counts and times. Training time excludes evaluation; runs that
used different kernels or GPUs are only comparable in tokens.

  python research/curves.py outputs/research/runA outputs/research/runB [--png out.png]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(run):
    rows = [json.loads(line) for line in (Path(run) / "metrics.jsonl").open()]
    val = [(r["tokens"], r.get("train_time", np.nan), r["val_loss"]) for r in rows if "val_loss" in r]
    res = Path(run) / "result.json"
    final = json.loads(res.read_text())["final_val_loss"] if res.exists() else None
    return np.array(val, dtype=float), final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--png", default="")
    args = ap.parse_args()
    data = {Path(r).name: load(r) for r in args.runs}
    for name, (v, final) in data.items():
        print(f"{name}: {len(v)} evals, last at {v[-1, 0] / 1e6:.0f}M tokens / {v[-1, 1] / 60:.0f} min, "
              f"val {v[-1, 2]:.4f}" + (f", final (2048 windows) {final:.4f}" if final else ""))
    top = min(v[-1, 0] for v, _ in data.values())
    marks = [x for x in (5e7, 1e8, 2.5e8, 5e8, 1e9, 1.6e9, 2e9, 4e9, 8e9) if x <= top]
    print("\nval loss at common token counts:")
    print("tokens   " + "".join(f"{n[:28]:>30s}" for n in data))
    for x in marks:
        print(f"{x / 1e6:6.0f}M " + "".join(f"{np.interp(x, v[:, 0], v[:, 2]):30.4f}" for v, _ in data.values()))
    tmax = min(np.nanmax(v[:, 1]) for v, _ in data.values())
    print("\nval loss at common training times:")
    for x in np.linspace(tmax / 5, tmax, 5):
        print(f"{x / 60:6.0f}min " + "".join(f"{np.interp(x, v[:, 1], v[:, 2]):30.4f}" for v, _ in data.values()))
    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for name, (v, _) in data.items():
            ax[0].plot(v[:, 0] / 1e9, v[:, 2], label=name)
            ax[1].plot(v[:, 1] / 3600, v[:, 2], label=name)
        for a_, xl in zip(ax, ("training tokens (B)", "training time (h)")):
            a_.set_xlabel(xl)
            a_.set_ylabel("val loss")
            a_.set_ylim(top=min(2.0, max(v[:, 2].max() for v, _ in data.values())))
            a_.grid(alpha=0.3)
        ax[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.png, dpi=120)
        print(f"wrote {args.png}")


if __name__ == "__main__":
    main()
