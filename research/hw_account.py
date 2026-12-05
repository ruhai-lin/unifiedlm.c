"""
Per-token hardware account of decoding, first order (bytes moved and multiply-adds, no timing): UnifiedLM under
sparse execution against the parameter-matched Llama and Gated DeltaNet baselines of research/baselines.py.

Precision: weights INT8; dynamic state FP16 for all three (UnifiedLM S and n, Llama K and V, GDN S).
Weight bytes are shared by every sequence of a batch; state bytes belong to one sequence and do not amortise.

UnifiedLM, per block and token, at the operating point read top-A, write top-A_w, drop state below share eps:
  * key scan: all M keys, M (d+1) bytes and M d MACs (the dense part that remains);
  * reads: the A_eff cells with nonzero weight among the top A: mu rows (d B, weights) and S, n rows (2d + 2 B,
    plus a 4 B timestamp for lazy decay), A_eff d MACs each for mu and S;
  * writes: A_w rows of S, n (the previous token's top cells, already read), A_w d MACs;
  * W_v, the short conv and the norm: dense, d^2 + 5d;
  * state of one sequence: the live rows (fast-memory share n/(w+n) >= eps), or all M rows without dropping.
  Optional: an LRU cache of C rows per block for one sequence removes the hit fraction of the row reads.
Llama: all weights per token; K and V of every past token (6 layers x 2 x d x 2 B per token of context).
GDN: all weights per token; reading and writing the fixed state (6 layers x 6 heads x 48 x 96 x 2 B).
The output layer (V x d, tied with the embedding) is the same for all three and is listed once.

Inputs: outputs/research/scale-M*/ckpt_003815.{state,points}.json (research/eval_state.py).

  python research/hw_account.py [--A 128] [--Aw 32] [--eps 0.01] [--C 1024]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d, BLOCKS, LAYERS, V = 288, 12, 6, 32000
STATE_ROW = 2 * d + 2 + 4               # S, n, timestamp
NON_EMB = {1024: 8115384, 4096: 29422776, 8192: 57832632, 16384: 114652344}   # all three archs within 0.01%
GDN_STATE = LAYERS * 6 * 48 * 96 * 2
CONTEXTS = (1024, 8192, 32768, 131072)


def unified(M, A_eff, Aw, live, hit=0.0):
    fetched = A_eff * (1 - hit)
    written = Aw if hit == 0 else min(Aw, fetched)     # with a cache, a dirty row is written back once per fetch
    return {"weights": BLOCKS * (M * (d + 1) + fetched * d + d * d + 5 * d),
            "keys": BLOCKS * M * (d + 1),
            "state_io": BLOCKS * (fetched + written) * STATE_ROW,
            "state_live": BLOCKS * live * STATE_ROW, "state_full": BLOCKS * M * STATE_ROW,
            "macs": BLOCKS * (M * d + 2 * A_eff * d + Aw * d + d * d + 4 * d)}


def llama(M, T):
    kv = LAYERS * 2 * d * 2 * T
    return {"weights": NON_EMB[M], "state_io": kv + LAYERS * 2 * d * 2, "state": kv,
            "macs": NON_EMB[M] + LAYERS * 2 * d * T}


def gdn(M):
    return {"weights": NON_EMB[M], "state_io": 2 * GDN_STATE, "state": GDN_STATE,
            "macs": NON_EMB[M] + LAYERS * 6 * 3 * 48 * 96}


def fmt(x):
    return f"{x / 1e6:.1f} MB" if x >= 1e6 else f"{x / 1e3:.0f} KB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", type=int, default=128)
    ap.add_argument("--Aw", type=int, default=32)
    ap.add_argument("--eps", default="0.01")
    ap.add_argument("--C", default="1024")
    args = ap.parse_args()
    pt = f"{args.A}/{args.Aw}/{args.eps}"
    print(f"Operating point: read top-{args.A}, write top-{args.Aw}, drop state below share {args.eps}. Per token, "
          f"decoding. Output layer for every architecture: {fmt(V * d)} INT8, {V * d / 1e6:.1f} M MACs (not included).\n")
    out = {}
    rows = []
    for M in NON_EMB:
        base = ROOT / f"outputs/research/scale-M{M}/ckpt_003815"
        try:
            st = json.loads(base.with_suffix(".state.json").read_text())
            pts = json.loads(base.with_suffix(".points.json").read_text())
        except FileNotFoundError:
            continue
        s = st[f"A{args.A}"]
        u = unified(M, s["A_eff"], args.Aw, s["live"][args.eps])
        uc = unified(M, s["A_eff"], args.Aw, s["live"][args.eps], s["lru"][args.C])
        dense, sparse = pts["dense"]["loss"], pts.get(pt, {}).get("loss", float("nan"))
        out[M] = {"unified": u, "unified_cached": uc, "support": s["support"], "A_eff": s["A_eff"],
                  "lru_hit": s["lru"][args.C], "live_rows": s["live"][args.eps], "loss_dense": dense,
                  "loss_sparse": sparse, "llama": {T: llama(M, T) for T in CONTEXTS}, "gdn": gdn(M)}
        rows.append(M)
    print("| M | loss dense → sparse | support / A_eff | weights read (keys) | state I/O | state per sequence "
          "(live / all) | MACs | state I/O with LRU " + args.C + " rows/block (hit) |")
    print("|---|---|---|---|---|---|---|---|")
    for M in rows:
        o, u, uc = out[M], out[M]["unified"], out[M]["unified_cached"]
        print(f"| {M} | {o['loss_dense']:.4f} → {o['loss_sparse']:.4f} | {o['support']:.0f} / {o['A_eff']:.0f} | "
              f"{fmt(u['weights'])} ({fmt(u['keys'])}) | {fmt(u['state_io'])} | {fmt(u['state_live'])} / "
              f"{fmt(u['state_full'])} | {u['macs'] / 1e6:.1f} M | {fmt(uc['state_io'])} ({o['lru_hit']:.2f}) |")
    print("\nSame non-embedding parameters, every weight read per token:\n")
    print("| M-equiv | weights read | Llama state I/O = KV cache at T = 1K / 8K / 32K / 128K | GDN state I/O (state) "
          "| MACs Llama T=1K / 128K, GDN |")
    print("|---|---|---|---|---|")
    for M in rows:
        o = out[M]
        kv = " / ".join(fmt(o["llama"][T]["state_io"]) for T in CONTEXTS)
        print(f"| {M} | {fmt(NON_EMB[M])} | {kv} | {fmt(o['gdn']['state_io'])} ({fmt(o['gdn']['state'])}) | "
              f"{o['llama'][1024]['macs'] / 1e6:.1f} M / {o['llama'][131072]['macs'] / 1e6:.1f} M, "
              f"{o['gdn']['macs'] / 1e6:.1f} M |")
    (ROOT / "outputs/research/evals/hw_account.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
