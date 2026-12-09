"""
How much of a dense training step multiplies exact zeros: the ReLU^2 address r (B,T,M) of a research/train.py
checkpoint, per block, on fixed validation windows (FP32 reference forward).

  density      nonzero fraction of r (= of q, and of k = r shifted by one token)
  skew         sum_i |A_i|^2 / (M (p T)^2), A_i = tokens where cell i is active: 1 if activity were spread
               evenly over cells; the cost of cell-major (inverted list) products scales with sum_i |A_i|^2
  qk_useful    nonzero products in the causal scores q_t . k_s, s <= t, as a fraction of T^2 M / 2
  union(C)     cells active anywhere in a chunk of C consecutive tokens, as a fraction of M (what a chunk
               would have to touch if computed on its active cells only)
  tile_zero    fraction of (16 tokens x 64 cells) tiles of r that are all zero (skippable by a block-sparse
               tensor-core product), with cells in their trained order and after sorting cells by activity

  python research/sparsity.py outputs/research/<run>/ckpt_XXXXXX.pt [--windows 8]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import torch  # noqa: E402

from eval_windows import load  # noqa: E402
from train import val_windows  # noqa: E402


def tile_zero(nz, tt=16, tc=64):
    """nz: (T, M) bool -> fraction of (tt x tc) tiles with no nonzero"""
    T, M = nz.shape
    t = nz[: T // tt * tt, : M // tc * tc].reshape(T // tt, tt, M // tc, tc)
    return (~t.any(3).any(1)).float().mean().item()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--windows", type=int, default=8)
    args = ap.parse_args()
    model, c = load(args.ckpt)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _ = val_windows(c["final_eval_windows"], c["seq_len"], dataset=c.get("dataset", "fineweb"))
    rows = rows[torch.linspace(0, len(rows) - 1, args.windows).long()]
    x = rows[:, :-1].contiguous().cuda()
    B, T = x.shape
    h = model.tok_embeddings(x)
    res = {"ckpt": args.ckpt, "windows": B, "T": T, "blocks": []}
    for li, layer in enumerate(model.layers):
        hn = layer.norm(h)
        u = layer.conv(hn.transpose(1, 2))[..., :T].transpose(1, 2)
        r = layer.code(u).float()
        M = r.size(-1)
        nz = r > 0
        p = nz.float().mean().item()
        cnt = nz.float().sum(1)                                   # (B, M) |A_i| per window
        skew = ((cnt ** 2).sum(1) / (M * (p * T) ** 2)).mean().item()
        k = torch.nn.functional.pad(nz.float(), (0, 0, 1, 0))[:, :-1]
        useful = torch.tril(nz.float() @ k.transpose(1, 2)).sum((1, 2)).mean().item() / (T * T * M / 2)
        union = {}
        for C in (16, 64, 256, 1024):
            union[str(C)] = nz.reshape(B, T // C, C, M).any(2).float().mean().item()
        order = cnt.sum(0).argsort(descending=True)
        tz = sum(tile_zero(nz[b]) for b in range(B)) / B
        tz_sorted = sum(tile_zero(nz[b][:, order]) for b in range(B)) / B
        res["blocks"].append({"density": p, "support": p * M, "skew": skew, "qk_useful": useful, "union": union,
                              "tile_zero": tz, "tile_zero_sorted": tz_sorted})
        print(f"block {li}: density {p:.3f} (support {p * M:.0f}/{M}), skew {skew:.1f}, qk useful {useful:.4f}, "
              f"union C=16/64/256/1024 {' / '.join(f'{v:.2f}' for v in union.values())}, "
              f"zero tiles {tz:.3f} (activity-sorted {tz_sorted:.3f})", flush=True)
        h = layer(h)
    avg = lambda key: sum(b[key] for b in res["blocks"]) / len(res["blocks"])   # noqa: E731
    res["mean"] = {k_: avg(k_) for k_ in ("density", "support", "skew", "qk_useful", "tile_zero", "tile_zero_sorted")}
    print("mean", {k_: round(v, 4) for k_, v in res["mean"].items()})
    Path(args.ckpt).with_suffix(".sparsity.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
