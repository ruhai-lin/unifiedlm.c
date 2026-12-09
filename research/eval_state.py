"""
Memory-side measurements of sparse execution on a research/train.py checkpoint (block forgetting), for the
per-token hardware account (research/hw_account.py). Decoding one sequence; every block reads its top-A cells
(renormalised) and writes the top-A_w cells of the previous token's address.

  * A_eff: cells with nonzero weight among the top A (relu^2 addresses can have fewer than A);
  * LRU hit rate of the reads for an on-chip cache of C rows per block, from stack distances: a read hits when
    the rows touched at or after the token that last read this cell number at most C (exact for one read per
    token; with several, within a few percent of a sequential LRU simulation for C >= A);
  * window hit rate: the cell was read within the last 64 tokens (the measure in eval_access.py);
  * working set: distinct cells read in the last 64 / 256 tokens;
  * support: cells with nonzero address weight before truncation;
  * live reads: read cells whose fast-memory share is at least eps at that token (only these need their state
    row once rows below eps are dropped);
  * live state at the end of the window: cells whose fast-memory share n_i / (w_i + n_i) exceeds eps. A cell
    below eps can drop its state (S_i, n_i) with a read error at most eps * |S_i / n_i - mu_i|. The loss with
    every read ignoring the state of cells below eps (--evict) measures that directly;
  * loss of this execution, for reference (exact top-A, dense key scan).

  python research/eval_state.py outputs/research/<run>/ckpt_XXXXXX.pt [--A 64,128,256] [--Aw 16] [--windows 32]
                                [--evict_A 128 --evict 0.01,0.05,0.1]
  python research/eval_state.py <ckpt> --points 128/32/0,128/32/0.01 --windows 256
      losses only, per window, for dense and each operating point A/A_w/eps (eps 0: keep all state), with paired
      95% bootstrap intervals against dense; output <ckpt>.points.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import addressing  # noqa: E402
from eval_posthoc import nll, truncate  # noqa: E402
from model import ModelArgs, UnifiedLM  # noqa: E402
from train import val_windows  # noqa: E402

CAPS = (128, 256, 512, 1024, 2048, 4096, 8192)
EPS = (0.01, 0.05, 0.1)


@torch.no_grad()
def forward(model, x, A, Aw, trace=None, evict=None):
    T = x.size(1)
    h = model.tok_embeddings(x)
    t = torch.arange(T, device=x.device)
    causal = (t[:, None] >= t[None, :]).float()
    for layer in model.layers:
        hn = layer.norm(h)
        u = layer.conv(hn.transpose(1, 2))[..., :T].transpose(1, 2)
        r = layer.code(u).float()
        rr, rw = truncate(r, A, True), truncate(r, Aw, True)
        k = F.pad(rw, (0, 0, 1, 0))[:, :-1]
        D = causal * torch.exp(-layer.log_rate.exp() * (t[:, None] - t[None, :]).clamp(min=0))
        w = layer._w()
        n = D @ k
        live = (n / (w + n) >= evict).float() if evict else 1.0
        q = rr / (w + n * live)
        h = h + layer.mu(q * w) + (((q * live) @ k.transpose(1, 2)) * D) @ layer.val(hn).float()
        if trace is not None:
            top = rr.topk(A, -1)
            share, read = n / (w + n), rr > 0
            live_reads = torch.stack([(read & (share >= e)).sum(-1).float().mean() for e in EPS])
            ids = top.indices.to(torch.int16 if r.size(-1) <= 32767 else torch.int32)    # memory: traces of all windows
            trace.append((ids, top.values > 0, share[:, -1].clone(), (r > 0).sum(-1).float().mean(), live_reads))
    return model.output(model.norm(h)).float()


def access_stats(ids, ok, M):
    """ids, ok: (B,T,A) cells read per token and whether the weight is nonzero, B = sequences x blocks.
    Returns per row of B: LRU hits per capacity (len(CAPS),B), window-64 hits, working-set sums, reads."""
    B, T, A = ids.shape
    dev = ids.device
    caps = torch.tensor(CAPS, device=dev)
    recent = torch.full((B, M), -1.0, device=dev)
    lru = torch.zeros(len(CAPS), B, device=dev)
    win = torch.zeros(B, device=dev)
    ws = {64: torch.zeros(B, device=dev), 256: torch.zeros(B, device=dev)}
    for tt in range(T):
        cur, valid = ids[:, tt].long(), ok[:, tt]
        last = recent.gather(1, cur)
        seen = (last >= 0) & valid
        srt = recent.sort(1).values
        depth = M - torch.searchsorted(srt, last.contiguous(), right=False)    # rows touched at or after `last`
        lru += ((depth[None] <= caps[:, None, None]) & seen[None]).sum(2)
        win += (((tt - last) <= 64) & seen).sum(1)
        recent.scatter_(1, cur, torch.where(valid, torch.full_like(last, float(tt)), last))
        for W in ws:
            if tt >= W:
                ws[W] += (recent > tt - W).sum(1)
    ws = {W: v / (T - W) for W, v in ws.items()}
    return lru, win, ws, ok.sum((1, 2)).float()


def points(model, rows, args):
    from compare_windows import paired
    res = {}
    for pt in ["dense"] + args.points.split(","):
        A, Aw, e = (model.params.hidden_dim, model.params.hidden_dim, 0.0) if pt == "dense" else pt.split("/")
        per_window = []
        for i in range(0, len(rows), args.batch):
            a = rows[i:i + args.batch].cuda()
            x, y = a[:, :-1].contiguous(), a[:, 1:].contiguous()
            logits = forward(model, x, int(A), int(Aw), evict=float(e) or None)
            per_window += F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y).mean(1).tolist()
        res[pt] = {"loss": sum(per_window) / len(per_window), "per_window": per_window}
        msg = "" if pt == "dense" else " (%+.4f [%+.4f, %+.4f] vs dense)" % paired(per_window, res["dense"]["per_window"])
        print(f"M={model.params.hidden_dim} {pt}: loss {res[pt]['loss']:.4f}{msg}", flush=True)
    Path(args.ckpt).with_suffix(f".{args.points_tag}.json").write_text(json.dumps(res, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--A", default="64,128,256")
    ap.add_argument("--Aw", type=int, default=16)
    ap.add_argument("--tag", default="state", help="output: <ckpt>.<tag>.json")
    ap.add_argument("--evict_A", type=int, default=128)
    ap.add_argument("--evict", default="0.01,0.05,0.1")
    ap.add_argument("--points", default=None, help="A/Aw/eps,...: per-window losses only")
    ap.add_argument("--points_tag", default="points", help="output: <ckpt>.<points_tag>.json")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cuda")
    cfg = ck["config"]
    M = cfg["hidden_dim"]
    model = UnifiedLM(ModelArgs(dim=cfg["dim"], n_layers=cfg["n_layers"], hidden_dim=M, vocab_size=32000,
                                max_seq_len=cfg["seq_len"], prior=cfg["prior"])).cuda()
    addressing.install(model, cfg["addressing"])
    model.load_state_dict(ck["model"])
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _ = val_windows(cfg["final_eval_windows"], cfg["seq_len"], dataset=cfg.get("dataset", "fineweb"))
    rows = rows[torch.linspace(0, len(rows) - 1, args.windows).long()]
    if args.points:
        return points(model, rows, args)
    L = cfg["n_layers"]
    res = {"M": M, "Aw": args.Aw, "windows": args.windows, "caps": list(CAPS), "eps": list(EPS),
           "horizon": [1 / blk.log_rate.exp().item() for blk in model.layers],
           "w_median": [blk._w().median().item() for blk in model.layers]}
    for A in [int(a) for a in args.A.split(",")]:
        trace, tot = [], 0.0
        for i in range(0, len(rows), args.batch):
            a = rows[i:i + args.batch].cuda()
            x, y = a[:, :-1].contiguous(), a[:, 1:].contiguous()
            tot += nll(forward(model, x, A, args.Aw, trace), y) * len(a)
        N = len(trace) // L
        ids = torch.stack([torch.cat([trace[j * L + li][0] for j in range(N)]) for li in range(L)])   # (L,N,T,A)
        ok = torch.stack([torch.cat([trace[j * L + li][1] for j in range(N)]) for li in range(L)])
        share = torch.stack([torch.cat([trace[j * L + li][2] for j in range(N)]) for li in range(L)])  # (L,N,M)
        support = sum(t_[3].item() for t_ in trace) / len(trace)
        live_reads = (sum(t_[4] for t_ in trace) / len(trace)).tolist()
        del trace
        Ln, Nw, T = ids.shape[:3]
        lru, win, ws, reads = access_stats(ids.flatten(0, 1), ok.flatten(0, 1), M)
        lru, win, reads = lru.view(-1, Ln, Nw).sum(2), win.view(Ln, Nw).sum(1), reads.view(Ln, Nw).sum(1)
        ws = {W: v.view(Ln, Nw).mean(1) for W, v in ws.items()}
        del ids, ok
        torch.cuda.empty_cache()
        per_block = []
        for li in range(L):
            per_block.append({"lru": {str(c): (lru[ci, li] / reads[li]).item() for ci, c in enumerate(CAPS)},
                              "win64": (win[li] / reads[li]).item(),
                              "working_set": {str(W): v[li].item() for W, v in ws.items()},
                              "A_eff": (reads[li] / (Nw * T)).item(),
                              "live": {str(e): (share[li] > e).sum(1).float().mean().item() for e in EPS}})
        avg = lambda f: sum(f(b) for b in per_block) / L   # noqa: E731
        res[f"A{A}"] = {
            "loss": tot / len(rows), "support": support, "A_eff": avg(lambda b: b["A_eff"]),
            "live_reads": {str(e): v for e, v in zip(EPS, live_reads)},
            "win64": avg(lambda b: b["win64"]),
            "lru": {c: avg(lambda b, c=c: b["lru"][c]) for c in per_block[0]["lru"]},
            "working_set": {w: avg(lambda b, w=w: b["working_set"][w]) for w in per_block[0]["working_set"]},
            "live": {e: avg(lambda b, e=e: b["live"][e]) for e in per_block[0]["live"]},
            "per_block": per_block}
        r = res[f"A{A}"]
        print(f"M={M} A={A} Aw={args.Aw}: loss {r['loss']:.4f}, support {r['support']:.0f}, A_eff {r['A_eff']:.1f}, "
              f"window-64 hit {r['win64']:.3f}, "
              f"LRU hit {{{', '.join(f'{c}: {v:.3f}' for c, v in r['lru'].items())}}}, working set "
              f"{{{', '.join(f'{w}: {v:.0f}' for w, v in r['working_set'].items())}}}, live rows "
              f"{{{', '.join(f'{e}: {v:.0f}' for e, v in r['live'].items())}}}", flush=True)
    for e in [float(v) for v in args.evict.split(",")] if args.evict else []:
        tot = 0.0
        for i in range(0, len(rows), args.batch):
            a = rows[i:i + args.batch].cuda()
            x, y = a[:, :-1].contiguous(), a[:, 1:].contiguous()
            tot += nll(forward(model, x, args.evict_A, args.Aw, evict=e), y) * len(a)
        res.setdefault("evict", {})[str(e)] = tot / len(rows)
        print(f"M={M} A={args.evict_A} Aw={args.Aw}, state of cells below share {e} ignored: loss {tot / len(rows):.4f}",
              flush=True)
    Path(args.ckpt).with_suffix(f".{args.tag}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
