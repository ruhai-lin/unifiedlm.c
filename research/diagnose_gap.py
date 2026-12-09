"""
Where two models' validation losses differ, token by token, on the same windows (TinyStories by default): by position
in the window, by position in the story (tokens since the last BOS), and by whether the target token already appeared
earlier in the same story (an in-context repeat, which attention can copy) and how far back.

  python research/diagnose_gap.py <ckpt_a> <ckpt_b> [--windows 256]
  (either checkpoint may be a research/train.py checkpoint or a llama2.c one)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from eval_full import load  # noqa: E402
from train import val_windows  # noqa: E402


@torch.no_grad()
def token_losses(model, rows, batch=8):
    out = []
    with torch.autocast("cuda", enabled=False):
        for i in range(0, len(rows), batch):
            a = rows[i:i + batch].cuda()
            x, y = a[:, :-1].contiguous(), a[:, 1:].contiguous()
            out.append(F.cross_entropy(model(x, y).float().flatten(0, 1), y.flatten(), reduction="none")
                       .view_as(y).cpu())
    return torch.cat(out).numpy()


def classes(rows):
    """per target token: position in window, tokens since the last BOS (story position), and the distance back to
    the previous occurrence of the same token id in the same story (0 = first occurrence)"""
    y = rows[:, 1:].numpy()
    x = rows[:, :-1].numpy()
    N, T = y.shape
    story_pos = np.zeros((N, T), dtype=np.int64)
    back = np.zeros((N, T), dtype=np.int64)
    for n in range(N):
        last_bos, seen = -1, {}
        for t in range(T):
            if x[n, t] == 1:            # the input at t is BOS: a new story starts, y[t] is its first token
                last_bos, seen = t, {}
            story_pos[n, t] = t - last_bos if last_bos >= 0 else t + 1000000   # unknown start (window began mid-story)
            tok = y[n, t]
            back[n, t] = t - seen[tok] if tok in seen else 0
            seen[tok] = t
    return np.broadcast_to(np.arange(T), (N, T)), story_pos, back


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--windows", type=int, default=256)
    ap.add_argument("--dataset", default="tinystories")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _ = val_windows(2048, 1024, dataset=args.dataset)
    rows = rows[torch.linspace(0, len(rows) - 1, args.windows).long()]
    la = token_losses(load(args.a)[0], rows)
    lb = token_losses(load(args.b)[0], rows)
    pos, spos, back = classes(rows)
    print(f"A = {args.a}\nB = {args.b}\nall tokens: A {la.mean():.4f}, B {lb.mean():.4f}, A - B {la.mean() - lb.mean():+.4f}")

    def row(name, m):
        if m.sum() == 0:
            return
        print(f"  {name:34s} {m.mean() * 100:5.1f}% of tokens   A {la[m].mean():.4f}   B {lb[m].mean():.4f}   "
              f"A - B {la[m].mean() - lb[m].mean():+.4f}   share of the gap {(la - lb)[m].sum() / (la - lb).sum() * 100:5.1f}%")
    print("by position in the window:")
    for lo, hi in ((0, 16), (16, 64), (64, 256), (256, 1024)):
        row(f"[{lo}, {hi})", (pos >= lo) & (pos < hi))
    print("by position in the story (tokens since BOS; windows that start mid-story excluded):")
    for lo, hi in ((0, 8), (8, 32), (32, 128), (128, 512), (512, 100000)):
        row(f"[{lo}, {hi})", (spos >= lo) & (spos < hi))
    print("by repetition of the target token within the story:")
    row("first occurrence in the story", back == 0)
    for lo, hi in ((1, 8), (8, 32), (32, 128), (128, 2048)):
        row(f"repeat, previous occurrence {lo}-{hi - 1} back", (back >= lo) & (back < hi))


if __name__ == "__main__":
    main()
