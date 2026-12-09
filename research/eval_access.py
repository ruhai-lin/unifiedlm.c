"""
Q3 and Q4 of the FineWeb plan on a research/train.py checkpoint (block forgetting, relu2 or softmax address):

  Q4 addressing without scanning all keys: per block, k-means the keys into ~sqrt(M) clusters; a token scores
     the cluster centroids (plus the cluster's largest bias), scans only the cells of its top-p clusters, and
     keeps the top-A of those. Reported: keys scanned per token, recall of the true top-A cells, loss.
  Q3 off-chip traffic: with every block reading its top-A cells (A=64), how often a read hits (a) a fixed set
     of the C most frequently read cells kept on chip, (b) a cell this sequence read within the last 64 tokens.
     Bytes per token per block = A * (1 - hit rate) * row bytes, rows of mu (int8, d B) + state S (fp16, 2d B)
     + n, w, timestamp (8 B).

  python research/eval_access.py outputs/research/<run>/ckpt_XXXXXX.pt [--windows 32]
"""
import argparse
import json
import math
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


def kmeans(X, k, iters=20, seed=0):
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g, device=X.device)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        for j in range(k):
            sel = X[a == j]
            if len(sel):
                C[j] = sel.mean(0)
    return C, torch.cdist(X, C).argmin(1)


@torch.no_grad()
def forward(model, x, A, index=None, p=None, trace=None):
    """index: per block (centroids, cluster of each cell, largest bias per cluster). trace: list to collect the
    top-A cell ids per block."""
    T = x.size(1)
    h = model.tok_embeddings(x)
    t = torch.arange(T, device=x.device)
    causal = (t[:, None] >= t[None, :]).float()
    recalls = []
    for i, layer in enumerate(model.layers):
        hn = layer.norm(h)
        u = layer.conv(hn.transpose(1, 2))[..., :T].transpose(1, 2)
        r = layer.code(u).float()
        true_top = r.topk(A, -1).indices
        null = (1 - r.sum(-1, keepdim=True)).clamp(min=0)
        if index is not None and index[i][0] == "query":
            _, Qc, lists = index[i]                                        # query centroids, candidate mask per centroid
            near = torch.cdist(u.float().flatten(0, 1), Qc).topk(p, largest=False).indices    # (B*T,p)
            ok = lists[near].any(1).view_as(r)
            r = r * ok
            recalls.append(ok.gather(-1, true_top).float().mean().item())
        elif index is not None:
            Cn, assign, bmax = index[i]
            cs = u.float() @ Cn.t() + bmax                                   # (B,T,nc) centroid scores
            chosen = cs.topk(p, -1).indices                                  # (B,T,p)
            ok = (assign[None, None, :, None] == chosen[:, :, None, :]).any(-1)   # (B,T,M) cells scanned
            r = r * ok
            recalls.append(ok.gather(-1, true_top).float().mean().item())
        rr = truncate(r, A, True) if index is None else _renorm_kept(r, A, null)
        if trace is not None:
            trace.append(rr.topk(A, -1).indices)
        k = F.pad(rr, (0, 0, 1, 0))[:, :-1]
        D = causal * torch.exp(-layer.log_rate.exp() * (t[:, None] - t[None, :]).clamp(min=0))
        w = layer._w()
        q = rr / (w + D @ k)
        h = h + layer.mu(q * w) + ((q @ k.transpose(1, 2)) * D) @ layer.val(hn).float()
    return model.output(model.norm(h)).float(), recalls


def _renorm_kept(r_masked, A, null):
    """top-A of the scanned cells, normalized as an index-based executor would: over the null component and the
    cells it actually kept (r is normalized over all cells, so divide by null + kept mass)."""
    top = r_masked.topk(A, -1)
    kept = torch.zeros_like(r_masked).scatter(-1, top.indices, top.values)
    return kept / (null + kept.sum(-1, keepdim=True)).clamp_min(1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--A", type=int, default=64)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cuda")
    cfg = ck["config"]
    M, d = cfg["hidden_dim"], cfg["dim"]
    model = UnifiedLM(ModelArgs(dim=d, n_layers=cfg["n_layers"], hidden_dim=M, vocab_size=32000,
                                max_seq_len=cfg["seq_len"], prior=cfg["prior"])).cuda()
    addressing.install(model, cfg["addressing"])
    model.load_state_dict(ck["model"])
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _ = val_windows(cfg["final_eval_windows"], cfg["seq_len"], dataset=cfg.get("dataset", "fineweb"))
    rows = rows[torch.linspace(0, len(rows) - 1, args.windows).long()]
    nc = int(round(math.sqrt(M)))
    index = []
    for layer in model.layers:
        K, b = layer.key.weight.float(), layer.key.bias.float()
        Cn, assign = kmeans(K, nc)
        bmax = torch.full((nc,), -1e9, device=K.device).scatter_reduce(0, assign, b, reduce="amax")
        index.append((Cn, assign, bmax))
    res = {"M": M, "A": args.A, "clusters": nc}
    # query-space index: cluster the queries u of held-out windows, keep for each query cluster the L cells most
    # often in its queries' top-A; a query scans the lists of its p nearest query clusters
    build = val_windows(cfg["final_eval_windows"], cfg["seq_len"], dataset=cfg.get("dataset", "fineweb"))[0][1::max(1, cfg["final_eval_windows"] // 64)][:64]
    qidx = []
    with torch.no_grad():
        us = [[] for _ in model.layers]
        tops = [[] for _ in model.layers]
        for i in range(0, len(build), 2):
            xb = build[i:i + 2, :-1].contiguous().cuda()
            hh = model.tok_embeddings(xb)
            for li, layer in enumerate(model.layers):
                hn = layer.norm(hh)
                uu = layer.conv(hn.transpose(1, 2))[..., :xb.size(1)].transpose(1, 2)
                rr0 = layer.code(uu).float()
                us[li].append(uu.float().flatten(0, 1))
                tops[li].append(rr0.topk(args.A, -1).indices.flatten(0, 1))
                hh = layer(hh)
    for li in range(len(model.layers)):
        U, TP = torch.cat(us[li]), torch.cat(tops[li])
        Qc, qa = kmeans(U[torch.randperm(len(U), device=U.device)[:20000]], 256, iters=15)
        qa = torch.cdist(U, Qc).argmin(1)
        cnt = torch.zeros(256, M, device=U.device)
        cnt.index_put_((qa[:, None].expand_as(TP).flatten(), TP.flatten()), torch.ones(TP.numel(), device=U.device), accumulate=True)
        L = min(M, max(args.A * 4, M // 16))
        lists = torch.zeros(256, M, dtype=torch.bool, device=U.device).scatter(1, cnt.topk(L, -1).indices, True)
        qidx.append(("query", Qc, lists))
    res["query_list_len"] = L

    def run(idx=None, p=None, trace=None):
        tot, rec = 0.0, []
        for i in range(0, len(rows), args.batch):
            a = rows[i:i + args.batch].cuda()
            x, y = a[:, :-1].contiguous(), a[:, 1:].contiguous()
            logits, r = forward(model, x, args.A, idx, p, trace)
            tot += nll(logits, y) * len(a)
            rec += r
        return tot / len(rows), (sum(rec) / len(rec) if rec else 1.0)

    trace = []
    res["topA_loss"], _ = run(trace=trace)
    print(f"M={M} exact top-{args.A}: loss {res['topA_loss']:.4f} (keys scanned {M})", flush=True)
    for p in (1, 2, 4, 8, 16):
        if p > nc:
            break
        loss, recall = run(index, p)
        scanned = nc + p * M / nc
        res[f"index_p{p}"] = {"loss": loss, "recall": recall, "keys_scanned": scanned}
        print(f"M={M} index p={p}: loss {loss:.4f}, recall of top-{args.A} {recall:.3f}, keys scanned {scanned:.0f}", flush=True)
    for p in (1, 2, 4):
        loss, recall = run(qidx, p)
        res[f"qindex_p{p}"] = {"loss": loss, "recall": recall, "candidates_max": p * L, "centroids": 256}
        print(f"M={M} query index p={p}: loss {loss:.4f}, recall of top-{args.A} {recall:.3f}, "
              f"scans 256 centroids + at most {p * L} keys", flush=True)
    # Q3: hit rates of the top-A reads, per block
    L = len(model.layers)
    hot, reuse = [], []
    for li in range(L):
        ids = torch.cat([trace[j * L + li] for j in range(len(trace) // L)], 0)    # (N,T,A)
        freq = torch.bincount(ids.flatten(), minlength=M).float()
        order = freq.argsort(descending=True)
        cov = {C: (freq[order[:C]].sum() / freq.sum()).item() for C in (64, 256, 1024, 4096) if C < M}
        hot.append(cov)
        N, T, A = ids.shape
        hit = 0.0
        recent = torch.zeros(N, M, device=ids.device) - 1e9
        hits, total = 0, 0
        for tt in range(T):
            cur = ids[:, tt]
            last = recent.gather(1, cur)
            hits += ((tt - last) <= 64).sum().item()
            total += cur.numel()
            recent.scatter_(1, cur, float(tt))
        reuse.append(hits / total)
    res["hot_coverage"] = {str(C): sum(h[C] for h in hot) / L for C in hot[0]}
    res["reuse64"] = sum(reuse) / L
    row = d + 2 * d + 8
    res["bytes_per_token_per_block"] = {"no_cache": args.A * row, "reuse64": args.A * row * (1 - res["reuse64"])}
    print(f"M={M} hot-set coverage {res['hot_coverage']}, reuse within 64 tokens {res['reuse64']:.3f}, "
          f"bytes/token/block no cache {args.A * row}, with reuse {args.A * row * (1 - res['reuse64']):.0f}", flush=True)
    Path(args.ckpt).with_suffix(".access.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
