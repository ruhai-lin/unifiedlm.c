"""
Per-token hardware account of decoding, first order (bytes moved and multiply-adds, no timing): UnifiedLM under
sparse execution against the parameter-matched Llama and Gated DeltaNet baselines of research/baselines.py.

Precision: weights INT8; dynamic state FP16 for all three (UnifiedLM S and n, Llama K and V, GDN S).
Weight bytes are shared by every sequence of a batch; state bytes belong to one sequence and do not amortise.

UnifiedLM, per block and token, at the operating point read top-A, write top-A_w, drop state below share eps:
  * key scan: all M keys, M (d+1) bytes and M d MACs (the dense part that remains);
  * reads: the A_eff cells with nonzero weight among the top A read their mu row (d B, a weight); only those
    whose state is live (share n/(w+n) >= eps at that token) have an S, n row to read (2d + 2 B + 4 B timestamp);
    A_eff d MACs for mu and live-reads d for S;
  * writes: A_w rows of S, n (the previous token's top cells, read one token earlier), A_w d MACs;
  * W_v, the short conv and the norm: dense, d^2 + 5d;
  * state of one sequence: the live rows, or all M rows without dropping.
Llama: all weights per token; K and V of every past token (6 layers x 2 x d x 2 B per token of context).
GDN: all weights per token; reading and writing the fixed state (6 layers x 6 heads x 48 x 96 x 2 B).
The output layer (V x d, tied with the embedding) is the same for all three and is listed once.

Inputs: outputs/research/scale-M*/ckpt_003815.{state_w<Aw>,points*}.json (research/eval_state.py).

  python research/hw_account.py [--A 256] [--Aw 32] [--eps 0.01]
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


def unified(M, A_eff, live_reads, Aw, live):
    return {"weights": BLOCKS * (M * (d + 1) + A_eff * d + d * d + 5 * d),
            "keys": BLOCKS * M * (d + 1),
            "state_io": BLOCKS * (live_reads + Aw) * STATE_ROW,
            "state_live": BLOCKS * live * STATE_ROW, "state_full": BLOCKS * M * STATE_ROW,
            "macs": BLOCKS * (M * d + (A_eff + live_reads) * d + Aw * d + d * d + 4 * d)}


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
    ap.add_argument("--A", type=int, default=256)
    ap.add_argument("--Aw", type=int, default=32)
    ap.add_argument("--eps", default="0.01")
    ap.add_argument("--state_tag", default=None, help="default state_w<Aw>")
    ap.add_argument("--points_tag", default=None, help="default points (Aw 32) or points_w<Aw>")
    args = ap.parse_args()
    st_tag = args.state_tag or f"state_w{args.Aw}"
    pt_tag = args.points_tag or ("points" if args.Aw == 32 else f"points_w{args.Aw}")
    pt = f"{args.A}/{args.Aw}/{args.eps}"
    print(f"Operating point: read top-{args.A}, write top-{args.Aw}, drop state below share {args.eps}. Per token, "
          f"decoding. Output layer for every architecture: {fmt(V * d)} INT8, {V * d / 1e6:.1f} M MACs (not included).\n")
    out, rows = {}, []
    for M in NON_EMB:
        base = ROOT / f"outputs/research/scale-M{M}/ckpt_003815"
        try:
            s = json.loads(base.with_suffix(f".{st_tag}.json").read_text())[f"A{args.A}"]
            pts = json.loads(base.with_suffix(f".{pt_tag}.json").read_text())
        except (FileNotFoundError, KeyError):
            continue
        u = unified(M, s["A_eff"], s["live_reads"][args.eps], args.Aw, s["live"][args.eps])
        dense, sparse = pts["dense"]["loss"], pts.get(pt, {}).get("loss", float("nan"))
        out[M] = {"unified": u, "support": s["support"], "A_eff": s["A_eff"], "live_reads": s["live_reads"][args.eps],
                  "live_rows": s["live"][args.eps], "lru_1024": s["lru"]["1024"], "loss_dense": dense,
                  "loss_sparse": sparse, "llama": {T: llama(M, T) for T in CONTEXTS}, "gdn": gdn(M)}
        rows.append(M)
    print("| M | loss dense → sparse | support / A_eff / live reads | weights read (keys) | state I/O | "
          "state per sequence (live / all) | MACs |")
    print("|---|---|---|---|---|---|---|")
    for M in rows:
        o, u = out[M], out[M]["unified"]
        print(f"| {M} | {o['loss_dense']:.4f} → {o['loss_sparse']:.4f} | {o['support']:.0f} / {o['A_eff']:.0f} / "
              f"{o['live_reads']:.0f} | {fmt(u['weights'])} ({fmt(u['keys'])}) | {fmt(u['state_io'])} | "
              f"{fmt(u['state_live'])} / {fmt(u['state_full'])} | {u['macs'] / 1e6:.1f} M |")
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
    (ROOT / f"outputs/research/evals/hw_account_{args.A}_{args.Aw}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
