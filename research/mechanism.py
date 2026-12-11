"""
How UnifiedLM uses context, measured on trained checkpoints without retraining, against a llama2.c Transformer.

  attention   The fast read is y_dyn(t) = sum_{s<=t} a(t,s) v_s with the implicit attention
                  a(t,s) = lam^(t-s) sum_i r_{t,i} r_{s-1,i} / (w_i + n_i(t))
              (the P of the quadratic training form). For each query whose target token already occurred in the same
              story, the share of the dynamic weight sum_s a(t,s) that falls on those earlier occurrences, against the
              best softmax head of each Llama layer. The same share computed from the factors alone tells which one
              limits it: the address overlap o(t,s) = sum_i r_{t,i} r_{s-1,i}, the forgetting lam^(t-s), and the
              evidence normalisation 1/(w_i + n_i(t)).
  gain        Loss on the same target tokens (the last 64 positions of each window) when only the last C tokens are
              visible; the context gain G(C) = L(C=1) - L(C), both models on identical inputs.
  interv      Inference-time interventions on UnifiedLM: reset the fast memory at every BOS, scale every block's
              forgetting horizon, or sharpen the memory's address alone (top-A of r, renormalised; the static read keeps
              the full address); loss, fast-memory share, and the effective number of events mixed in a read cell,
              N_eff = (sum_s b_s)^2 / sum_s b_s^2 with b_s = lam^(t-s) r_{s-1,i}.
  redund      How different the dynamic contents m_i = S_i / n_i of the cells read together are, and how similar their
              evidence profiles b_{.,i} over past positions are.
  capacity    top-1 retrieval of strict induction sources vs how many past positions compete, ULM vs Llama.
  coupling    static prior vs context mean of the read cells, and what the convex combination displaces.
  rank        effective rank of the decayed write addresses and linear reconstruction of past values from the state.
  hdist       loss by distance to the target's previous occurrence with every forgetting horizon scaled, vs Llama.
  heads       research/vecw.py models: how different the channel groups' read patterns are, against Llama's heads.

  python research/mechanism.py <unified ckpt> <llama ckpt> --what attention,gain,interv,redund [--windows 32]
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from eval_full import load  # noqa: E402
from train import val_windows  # noqa: E402

DIST = ((0, 8), (8, 32), (32, 128), (128, 1025))


# ---------------------------------------------------------------- UnifiedLM reference forward (FP32), per block

def ulm_blocks(model, x, hscale=1.0, reset_bos=False, mem_topA=None, collect=False):
    """Forward of one window x (1, T). Yields per block a dict of r, k, n, q, D (and the static/dynamic parts) when
    collect, and returns the logits. hscale multiplies every forgetting horizon; reset_bos removes evidence written
    before the latest BOS; mem_topA keeps the A largest address weights (renormalised) for the memory's reads and
    writes while the static read keeps the full address."""
    T = x.size(1)
    h = model.tok_embeddings(x)
    t = torch.arange(T, device=x.device)
    causal = (t[:, None] >= t[None, :]).float()
    same = None
    if reset_bos:
        doc = (x[0] == 1).long().cumsum(0)
        same = (doc[:, None] == doc[None, :]).float()
    out = []
    for layer in model.layers:
        hn = layer.norm(h)
        u = layer.conv(hn.transpose(1, 2))[..., :T].transpose(1, 2)
        r = layer.code(u)[0].float()                                  # (T, M)
        rm = r
        if mem_topA:
            top = r.topk(mem_topA, -1)
            kept = torch.zeros_like(r).scatter(-1, top.indices, top.values)
            rm = kept * (r.sum(-1, keepdim=True) / kept.sum(-1, keepdim=True).clamp_min(1e-12))
        k = F.pad(rm, (0, 0, 1, 0))[:-1]
        rate = layer.log_rate.exp() / hscale
        D = causal * torch.exp(-rate * (t[:, None] - t[None, :]).clamp(min=0))
        if same is not None:
            D = D * same
        w = layer._w()
        n = D @ k
        qm = rm / (w + n)                                            # memory read coefficients
        v = layer.val(hn)[0].float()
        a = (qm @ k.t()) * D                                         # implicit attention (T, T)
        y_static = layer.mu((r / (w + n) * w)[None])[0]              # static read: always the full address
        y_dyn = a @ v
        if collect:
            out.append({"r": r, "k": k, "n": n, "q": qm, "D": D, "a": a, "w": w, "v": v, "rate": rate})
        h = h + (y_static + y_dyn)[None]
    return model.output(model.norm(h)).float(), out


# ---------------------------------------------------------------- Llama attention probabilities

def llama_attention(model, x):
    """softmax attention probabilities (L, H, T, T) of a llama2.c Transformer on x (1, T)"""
    from llama_model import apply_rotary_emb
    T = x.size(1)
    p = model.params
    H, hd = p.n_heads, p.dim // p.n_heads
    h = model.tok_embeddings(x)
    fc, fs = model.freqs_cos[:T], model.freqs_sin[:T]
    mask = torch.full((T, T), float("-inf"), device=x.device).triu(1)
    probs = []
    for layer in model.layers:
        at = layer.attention
        hh = layer.attention_norm(h)
        q, k = at.wq(hh).view(1, T, H, hd), at.wk(hh).view(1, T, H, hd)
        v = at.wv(hh).view(1, T, H, hd)
        q, k = apply_rotary_emb(q, k, fc, fs)
        s = (q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)) / math.sqrt(hd) + mask
        pr = s.float().softmax(-1)                                    # (1, H, T, T)
        probs.append(pr[0])
        o = (pr.to(v.dtype) @ v.transpose(1, 2)).transpose(1, 2).reshape(1, T, -1)
        h = h + at.wo(o)
        h = h + layer.feed_forward(layer.ffn_norm(h))
    return torch.stack(probs)


def repeat_queries(xw, strict=False):
    """xw: window of T+1 tokens. For each query t (predicting y_t = xw[t+1]): earlier input positions s <= t in the same
    story with xw[s] == y_t (copy sources), and the distance to the nearest one; story = since the latest BOS (or the
    window start)."""
    x, y = xw[:-1].tolist(), xw[1:].tolist()
    T = len(x)
    out = []
    start, seen = 0, {}
    for t in range(T):
        if x[t] == 1:
            start, seen = t, {}
        seen.setdefault(x[t], []).append(t)
        src = [s for s in seen.get(y[t], []) if s >= start]
        if src:
            if strict:   # induction: the token before the source equals the current token
                src = [s for s in src if s - 1 >= start and x[s - 1] == x[t] and s != t]
                if not src:
                    continue
            out.append((t, src, t - src[-1]))
    return out


@torch.no_grad()
def attention_analysis(um, lm, rows, nwin, strict=False):
    res = {"unified": {}, "llama": {}}
    acc = {}

    def add(key, dist, val):
        b = next(i for i, (lo, hi) in enumerate(DIST) if lo <= dist < hi)
        acc.setdefault(key, [[] for _ in DIST])[b].append(val)
    for wi in range(nwin):
        xw = rows[wi].cuda()
        x = xw[:-1][None]
        qs = repeat_queries(xw.cpu(), strict)
        if not qs:
            continue
        _, blocks = ulm_blocks(um, x, collect=True)
        P = llama_attention(lm, x)                                     # (L, H, T, T)
        T = x.size(1)
        tt = torch.tensor([q[0] for q in qs], device="cuda")
        tgt = torch.zeros(len(qs), T, device="cuda")
        for j, (_, src, _) in enumerate(qs):
            tgt[j, src] = 1.0
        dist = [q[2] for q in qs]
        chance = (tgt.sum(1) / (tt + 1).float()).tolist()
        for j, d in enumerate(dist):
            add("chance", d, chance[j])
        causal = (torch.arange(T, device="cuda")[None, :] <= tt[:, None]).float()
        for bi, b in enumerate(blocks):
            a = b["a"][tt]                                                 # (Q, T)
            o = (b["r"][tt] @ b["k"].t()) * causal                         # raw address overlap
            qn = (b["q"][tt] @ b["k"].t()) * causal                        # overlap with evidence normalisation
            D = b["D"][tt]
            variants = {"full": a, "no_forgetting": qn, "overlap_only": o, "overlap_forgetting": o * D}
            for name, m in variants.items():
                frac = ((m * tgt).sum(1) / m.sum(1).clamp_min(1e-30)).tolist()
                for j, d in enumerate(dist):
                    add(f"ulm_b{bi}_{name}", d, frac[j])
            share = a.sum(1).tolist()                                      # total dynamic weight
            snr = ((o * tgt).sum(1) / tgt.sum(1)) / ((o * (1 - tgt) * causal).sum(1) / ((1 - tgt) * causal).sum(1).clamp_min(1))
            for j, d in enumerate(dist):
                add(f"ulm_b{bi}_dynweight", d, share[j])
                add(f"ulm_b{bi}_overlap_snr", d, snr[j].item())
        for li in range(P.size(0)):
            fr = (P[li][:, tt] * tgt[None]).sum(-1)                        # (H, Q)
            best = fr.max(0).values.tolist()
            for j, d in enumerate(dist):
                add(f"llama_l{li}_besthead", d, best[j])
        del blocks, P
        torch.cuda.empty_cache()
    summary = {k: [float(np.mean(v)) if v else float("nan") for v in vals] for k, vals in acc.items()}
    counts = [len(v) for v in acc["chance"]]
    return summary, counts


@torch.no_grad()
def gain_analysis(um, lm, rows, nwin, ctxs=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 960)):
    """loss on the last 64 targets of each window with the last C tokens of context (the first target sees C)"""
    res = {}
    for name, model in (("unified", um), ("llama", lm)):
        losses = []
        for C in ctxs:
            tot, cnt = 0.0, 0
            for i in range(0, nwin, 8):
                a = rows[i:i + 8].cuda()
                T1 = a.size(1)                                 # T + 1
                x = a[:, T1 - 1 - 64 - C + 1:T1 - 1].contiguous()
                y = a[:, T1 - 1 - 64 - C + 2:T1].contiguous()
                logits = model(x, y).float()
                l = F.cross_entropy(logits[:, -64:].flatten(0, 1), y[:, -64:].flatten(), reduction="sum")
                tot += l.item()
                cnt += y[:, -64:].numel()
            losses.append(tot / cnt)
        res[name] = losses
    return list(ctxs), res


@torch.no_grad()
def gain_exact(um, lm, rows, nwin, ctxs=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 960), per_window=8, batch=64):
    """every target sees exactly C tokens: targets at positions 1023, 1015, ... of each window, input = the C tokens
    ending at the target's input position, loss of the last prediction only"""
    pos = [1023 - 8 * j for j in range(per_window)]
    res = {}
    for name, model in (("unified", um), ("llama", lm)):
        losses = []
        for C in ctxs:
            xs = torch.stack([rows[w, p - C + 1:p + 1] for w in range(nwin) for p in pos])
            ys = torch.stack([rows[w, p + 1] for w in range(nwin) for p in pos])
            tot = 0.0
            for i in range(0, len(xs), batch):
                logits = model(xs[i:i + batch].cuda().contiguous()).float()[:, -1]
                tot += F.cross_entropy(logits, ys[i:i + batch].cuda(), reduction="sum").item()
            losses.append(tot / len(xs))
        res[name] = losses
    return list(ctxs), res


@torch.no_grad()
def intervention_analysis(um, rows, nwin):
    """loss, fast share and N_eff (read-weighted) for inference-time interventions on UnifiedLM"""
    variants = [("baseline", {}), ("reset at BOS", {"reset_bos": True}),
                ("horizon x0.5", {"hscale": 0.5}), ("horizon x2", {"hscale": 2.0}), ("horizon x4", {"hscale": 4.0}),
                ("memory address top-64", {"mem_topA": 64}), ("memory address top-16", {"mem_topA": 16})]
    out = {}
    for name, kw in variants:
        tot, cnt, share, neff, wsum = 0.0, 0, [], [], []
        for wi in range(nwin):
            xw = rows[wi].cuda()
            x, y = xw[:-1][None], xw[1:][None]
            logits, blocks = ulm_blocks(um, x, collect=True, **kw)
            tot += F.cross_entropy(logits[0], y[0], reduction="sum").item()
            cnt += y.numel()
            sh, ne = [], []
            for b in blocks:
                dyn = b["q"] * b["n"]                                        # dynamic read weight per (t, i)
                sh.append((dyn.sum(1) / b["r"].sum(1).clamp_min(1e-12)).mean().item())
                D2 = b["D"] ** 2
                ssq = D2 @ (b["k"] ** 2)
                ne_ti = b["n"] ** 2 / ssq.clamp_min(1e-30)
                ne.append(((dyn * ne_ti).sum() / dyn.sum().clamp_min(1e-30)).item())
            share.append(sh)
            neff.append(ne)
            del blocks
        out[name] = {"loss": tot / cnt, "fast_share": np.mean(share, 0).tolist(), "n_eff": np.mean(neff, 0).tolist()}
        print(f"  {name:24s} loss {out[name]['loss']:.4f}   fast share by block "
              + " ".join(f"{v:.3f}" for v in out[name]["fast_share"])
              + "   N_eff by block " + " ".join(f"{v:.1f}" for v in out[name]["n_eff"]), flush=True)
    return out


@torch.no_grad()
def redundancy_analysis(um, rows, nwin, times=(255, 511, 767, 1023)):
    """for the cells read at a query time t: diversity of their dynamic contents m_i = S_i / n_i (0 = identical copies)
    and the read-weighted mean cosine similarity of their evidence profiles b_{s,i} = lam^(t-s) r_{s-1,i}"""
    acc = {}
    for wi in range(nwin):
        xw = rows[wi].cuda()
        _, blocks = ulm_blocks(um, xw[:-1][None], collect=True)
        for bi, b in enumerate(blocks):
            for t in times:
                prof = b["D"][t][:, None] * b["k"]                          # (T, M) evidence profile per cell
                n = prof.sum(0)
                rho = b["q"][t] * n                                          # dynamic read weight per cell
                act = (rho > 1e-6 * rho.max())
                if act.sum() < 2:
                    continue
                S = prof[:, act].t() @ b["v"]                                # (A, d)
                m = S / n[act][:, None]
                wgt = rho[act] / rho[act].sum()
                mbar = (wgt[:, None] * m).sum(0)
                div = ((wgt * ((m - mbar) ** 2).sum(1)).sum() / (wgt * (m ** 2).sum(1)).sum()).item()
                pn = F.normalize(prof[:, act].t(), dim=1)
                cos = pn @ pn.t()
                pcos = (wgt[:, None] * wgt[None, :] * cos).sum().item()
                ev = torch.linalg.eigvalsh((wgt[:, None] * m).t() @ m)        # weighted second moment of contents
                ev = ev.clamp_min(0)
                erank = (ev.sum() ** 2 / (ev ** 2).sum()).item()
                acc.setdefault(bi, []).append((div, pcos, erank, int(act.sum().item())))
        del blocks
    return {bi: np.mean(v, 0).tolist() for bi, v in sorted(acc.items())}


@torch.no_grad()
def joint_counterfactual(um, rows, nwin, per_window=6, ridges=(0.1, 1.0), strict=False):
    """Same trained addresses, two memories: the model's local posterior means (y = sum_s a(t,s) v_s) and the joint
    least-squares memory U* = argmin sum_s lam^(t-s) |k_s^T U - v_s|^2 + ridge |U|^2 read as r_t^T U* (the delta
    rule's fixed point). For queries whose target token occurred earlier in the story: is the value of an earlier
    occurrence the past value closest (cosine) to the read? Also the effective rank of the static contents mu_i of
    the cells read together, to compare with the dynamic contents."""
    acc = {}
    for wi in range(nwin):
        xw = rows[wi].cuda()
        qs = [q for q in repeat_queries(xw.cpu(), strict) if q[0] >= 64]
        if not qs:
            continue
        pick = [qs[j] for j in np.linspace(0, len(qs) - 1, min(per_window, len(qs))).astype(int)]
        _, blocks = ulm_blocks(um, xw[:-1][None], collect=True)
        for bi, (b, layer) in enumerate(zip(blocks, um.layers)):
            for (t, src, dist) in pick:
                k, v = b["k"][:t + 1].double(), b["v"][:t + 1].double()
                c = b["D"][t, :t + 1].double()
                reads = {"local mean": (b["a"][t, :t + 1].double() @ v)}
                G = k.t() @ (c[:, None] * k)
                rhs = k.t() @ (c[:, None] * v)
                rho = (b["q"][t] * b["n"][t]).double()
                act = rho > 1e-6 * rho.max()
                wgt = rho[act] / rho[act].sum()

                def erank(m):
                    ev = torch.linalg.eigvalsh((wgt[:, None] * m).t() @ m).clamp_min(0)
                    return (ev.sum() ** 2 / (ev ** 2).sum()).item()
                S = k.t()[act] @ (c[:, None] * v)
                acc.setdefault((bi, "erank local"), []).append((erank(S / b["n"][t][act].double()[:, None]), 0, 0))
                for rg in ridges:
                    U = torch.linalg.solve(G + rg * torch.eye(G.size(0), device=G.device, dtype=G.dtype), rhs)
                    reads[f"joint ridge {rg}"] = b["r"][t].double() @ U
                    acc.setdefault((bi, f"erank joint {rg}"), []).append((erank(U[act]), 0, 0))
                vn = F.normalize(v, dim=1)
                for name, y in reads.items():
                    cos = vn @ F.normalize(y, dim=0)
                    hit = float(int(cos.argmax().item()) in src)
                    margin = (cos[src].mean() - cos[[s_ for s_ in range(t + 1) if s_ not in src]].mean()).item()
                    acc.setdefault((bi, name), []).append((hit, margin, len(src) / (t + 1)))
            # effective rank of the static contents of the cells read at the picked queries
            for (t, src, dist) in pick:
                rho = b["q"][t] * b["w"]
                act = rho > 1e-6 * rho.max()
                mu = layer.mu.weight.t()[act].double()
                wgt = (rho[act] / rho[act].sum()).double()
                ev = torch.linalg.eigvalsh((wgt[:, None] * mu).t() @ mu).clamp_min(0)
                acc.setdefault((bi, "static mu erank"), []).append(((ev.sum() ** 2 / (ev ** 2).sum()).item(), 0, 0))
        del blocks
        torch.cuda.empty_cache()
    return {f"{bi}|{name}": np.mean(v, 0).tolist() for (bi, name), v in sorted(acc.items())}


@torch.no_grad()
def meanhead_analysis(lm, rows, nwin=32):
    """Llama loss when every layer's heads share one position weighting (the mean of its heads' attention
    probabilities; values and output projections unchanged): how much the trained Transformer relies on head diversity"""
    from llama_model import apply_rotary_emb

    def loss(x, y, layers):
        T = x.size(1)
        p = lm.params
        H, hd = p.n_heads, p.dim // p.n_heads
        h = lm.tok_embeddings(x)
        fc, fs = lm.freqs_cos[:T], lm.freqs_sin[:T]
        mask = torch.full((T, T), float("-inf"), device=x.device).triu(1)
        for li, layer in enumerate(lm.layers):
            at = layer.attention
            hh = layer.attention_norm(h)
            q, k = at.wq(hh).view(x.size(0), T, H, hd), at.wk(hh).view(x.size(0), T, H, hd)
            v = at.wv(hh).view(x.size(0), T, H, hd)
            q, k = apply_rotary_emb(q, k, fc, fs)
            pr = ((q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)) / math.sqrt(hd) + mask).softmax(-1)
            if li in layers:
                pr = pr.mean(1, keepdim=True).expand_as(pr)
            h = h + at.wo((pr @ v.transpose(1, 2)).transpose(1, 2).reshape(x.size(0), T, -1))
            h = h + layer.feed_forward(layer.ffn_norm(h))
        return F.cross_entropy(lm.output(lm.norm(h)).float().flatten(0, 1), y.flatten()).item()
    L = len(lm.layers)
    out = {}
    for name, layers in (("normal", set()), ("mean-head all layers", set(range(L))),
                         ("mean-head first half", set(range(L // 2))), ("mean-head second half", set(range(L // 2, L)))):
        ls = [loss(rows[i:i + 4, :-1].cuda().contiguous(), rows[i:i + 4, 1:].cuda().contiguous(), layers)
              for i in range(0, nwin, 4)]
        out[name] = float(np.mean(ls))
        print(f"  Llama {name:22s} loss {out[name]:.4f}  ({out[name] - out['normal']:+.4f})", flush=True)
    return out


@torch.no_grad()
def story_example(um, lm, ntok=36):
    """Implicit attention of the UnifiedLM block and the Llama head with the most weight on induction targets (s with
    x[s-1] == x[t]) for the first ntok tokens of the first validation story whose name recurs three times; rows
    normalised to sum 1"""
    from sentencepiece import SentencePieceProcessor
    sp = SentencePieceProcessor(model_file=str(ROOT / "tokenizer.model"))
    m = np.memmap(ROOT / "data/TinyStories_all_data/data00.bin", dtype=np.uint16, mode="r")
    bos = np.where(np.asarray(m[:2_000_000]) == 1)[0]
    best = None
    for a, b in zip(bos[:-1], bos[1:]):
        if b - a < 60:
            continue
        toks = m[a:a + ntok + 1].astype(np.int64)
        words = [sp.id_to_piece(int(t)) for t in toks[1:]]
        caps = [w for w in words if w.startswith("▁") and len(w) > 2 and w[1].isupper()
                and w not in ("▁The", "▁One", "▁Once", "▁She", "▁He", "▁They", "▁It")]
        if any(caps.count(w) >= 3 for w in set(caps)):
            best = toks
            break
    x = torch.tensor(best[None, :-1]).cuda()
    _, blocks = ulm_blocks(um, x, collect=True)
    P = llama_attention(lm, x)
    T, xs = x.size(1), x[0].tolist()
    ind = torch.zeros(T, T)
    for t in range(T):
        for s in range(1, t + 1):
            if xs[s - 1] == xs[t] and s != t:
                ind[t, s] = 1
    scores = [(P[li, hi].cpu() * ind).sum().item() for li in range(P.size(0)) for hi in range(P.size(1))]
    lh = int(np.argmax(scores))
    li, hi = lh // P.size(1), lh % P.size(1)
    norm = [(b["a"] / b["a"].sum(1, keepdim=True).clamp_min(1e-30)).cpu() for b in blocks]
    ub = int(np.argmax([(A * ind).sum().item() for A in norm]))
    print("story:", sp.decode(best[1:].tolist()))
    print(f"Llama head with the most induction weight: layer {li} head {hi}; UnifiedLM block {ub}")
    return {"labels": [sp.id_to_piece(int(t)).replace("▁", " ").strip() or "_" for t in best[:-1]],
            "unified_block": ub, "llama_layer": li, "llama_head": hi,
            "unified": [[round(float(norm[ub][t, s]), 4) for s in range(T)] for t in range(T)],
            "llama": [[round(float(P[li, hi, t, s]), 4) for s in range(T)] for t in range(T)]}


@torch.no_grad()
def horizon_by_distance(um, lm, rows, nwin, scales=(0.5, 1.0, 2.0, 4.0)):
    """Loss of UnifiedLM with every forgetting horizon scaled, split by how far back the target token last occurred
    in the same story (first occurrence; repeats 1-7, 8-31, 32-127, 128+ back), next to Llama on the same tokens:
    does a longer memory help the far repeats, and what does it cost the rest?"""
    from diagnose_gap import classes
    buckets = (("first occurrence", 0, 1), ("repeat 1-7 back", 1, 8), ("repeat 8-31 back", 8, 32),
               ("repeat 32-127 back", 32, 128), ("repeat 128+ back", 128, 10 ** 9))
    xs = rows[:nwin]
    _, _, back = classes(xs)
    back = torch.from_numpy(back.copy())
    out = {}
    for name, fn in [(f"unified horizon x{s_}", lambda x, s_=s_: ulm_blocks(um, x, hscale=s_)[0]) for s_ in scales] + \
                    [("llama", lambda x: lm(x, x).float())]:
        L = []
        for wi in range(nwin):
            xw = xs[wi].cuda()
            L.append(F.cross_entropy(fn(xw[:-1][None])[0], xw[1:], reduction="none").cpu())
        L = torch.stack(L)
        out[name] = {b: L[(back >= lo) & (back < hi)].mean().item() for b, lo, hi in buckets}
        out[name]["all"] = L.mean().item()
        print(f"  {name:22s} " + "  ".join(f"{b} {v:.4f}" for b, v in out[name].items()), flush=True)
    out["share"] = {b: ((back >= lo) & (back < hi)).float().mean().item() for b, lo, hi in buckets}
    return out


@torch.no_grad()
def capacity_analysis(um, lm, rows, nwin, t_buckets=((16, 64), (64, 256), (256, 1024)), min_back=0, max_back=32):
    """Retrieval under interference, on natural text: for strict induction queries whose nearest source is at most
    max_back tokens back (so forgetting changes little between buckets), is a true source the single past position
    with the largest weight? Top-1 hit rate bucketed by the query position t, i.e. by how many past positions
    compete: UnifiedLM blocks with their real implicit attention and with the raw address overlap r_t . r_(s-1)
    (no forgetting, no evidence normalisation), against every Llama head (the best fixed head per layer reported)."""
    acc = {}

    def add(key, t, hit):
        b = next((i for i, (lo, hi) in enumerate(t_buckets) if lo <= t < hi), None)
        if b is not None:
            acc.setdefault(key, [[] for _ in t_buckets])[b].append(hit)
    for wi in range(nwin):
        xw = rows[wi].cuda()
        x = xw[:-1][None]
        qs = [q for q in repeat_queries(xw.cpu(), strict=True) if min_back <= q[2] <= max_back]
        if not qs:
            continue
        _, blocks = ulm_blocks(um, x, collect=True)
        P = llama_attention(lm, x)
        T = x.size(1)
        tt = torch.tensor([q[0] for q in qs], device=x.device)
        future = torch.arange(T, device=x.device)[None, :] > tt[:, None]
        for bi, b in enumerate(blocks):
            for name, m in (("full", b["a"][tt]), ("overlap", b["r"][tt] @ b["k"].t())):
                top = m.masked_fill(future, -1.0).argmax(1).tolist()
                for j, q in enumerate(qs):
                    add(f"ulm_b{bi}_{name}", q[0], float(top[j] in q[1]))
        for li in range(P.size(0)):
            top = P[li][:, tt].argmax(-1).tolist()
            for h in range(P.size(1)):
                for j, q in enumerate(qs):
                    add(f"llama_l{li}_h{h}", q[0], float(top[h][j] in q[1]))
        del blocks, P
        torch.cuda.empty_cache()
    summary = {k: [float(np.mean(v)) if v else float("nan") for v in vals] for k, vals in acc.items()}
    counts = [len(v) for v in next(iter(acc.values()))]
    best = {}
    for li in sorted({int(k.split("_")[1][1:]) for k in summary if k.startswith("llama")}):
        heads = {k: v for k, v in summary.items() if k.startswith(f"llama_l{li}_")}
        k = max(heads, key=lambda k: np.nanmean(heads[k]))
        best[f"llama_l{li}_best"] = heads[k]
    return {"buckets": t_buckets, "counts": counts, "unified": {k: v for k, v in summary.items() if k.startswith("ulm")},
            "llama_best_head": best}


@torch.no_grad()
def coupling_analysis(um, rows, nwin=4, times=(255, 511, 767, 1023)):
    """How the static prior mu_i and the context mean m_i = S_i / n_i of the cells read at time t relate, and what the
    convex combination v_i = mu_i + p_i (m_i - mu_i), p_i = n_i / (w_i + n_i), does to the read: the cosine of mu_i and
    m_i weighted by the dynamic read weight r_i p_i; the static output the context displaces, |sum r p mu|, against the
    context's own contribution |sum r p m| and the full static read |sum r mu|; and the cosine of the displaced and
    added parts (near 1: context acts as a small correction of the same knowledge; near 0: unrelated knowledge)."""
    acc = {}
    for wi in range(nwin):
        xw = rows[wi].cuda()
        _, blocks = ulm_blocks(um, xw[:-1][None], collect=True)
        for bi, (b, layer) in enumerate(zip(blocks, um.layers)):
            mu = layer.mu.weight.t().float()                                    # (M, d)
            for t in times:
                r, n, w = b["r"][t], b["n"][t], b["w"]
                act = r > 0
                S = (b["D"][t][:, None] * b["k"]).t()[act] @ b["v"]             # (A, d) context sums of the read cells
                m = S / n[act].clamp_min(1e-12)[:, None]
                pi = n[act] / (w[act] + n[act])
                g = r[act] * pi                                                 # dynamic read weight per cell
                cos = F.cosine_similarity(mu[act], m, dim=1)
                disp = (g[:, None] * mu[act]).sum(0)
                add = (g[:, None] * m).sum(0)
                full = (r[act][:, None] * mu[act]).sum(0)
                acc.setdefault(bi, []).append(((g * cos).sum().item() / g.sum().clamp_min(1e-12).item(),
                                               disp.norm().item(), add.norm().item(), full.norm().item(),
                                               F.cosine_similarity(disp, add, dim=0).item()))
        del blocks
        torch.cuda.empty_cache()
    return {bi: np.mean(v, 0).tolist() for bi, v in sorted(acc.items())}


@torch.no_grad()
def history_rank(um, rows, nwin=4, t=1023, ages=((0, 16), (16, 64), (64, 256), (256, 1024)), ridge=1e-6):
    """How much of the past the dynamic state still holds, before any read: the state at time t is
    S = sum_s lam^(t-s) k_s v_s^T = K^T Lam V. Effective rank of Lam^(1/2) K (participation ratio of its singular values)
    and the relative error of the best linear reconstruction of each past value v_s from S (ridge least squares),
    by the age t - s. A small error means the information is in the state and only the read rule loses it."""
    acc = {}
    for wi in range(nwin):
        xw = rows[wi].cuda()
        _, blocks = ulm_blocks(um, xw[:-1][None], collect=True)
        for bi, b in enumerate(blocks):
            K = b["k"][:t + 1].double()                                          # (T, M) write addresses
            lam = b["D"][t, :t + 1].double()                                     # (T,) decay to time t
            V = b["v"][:t + 1].double()
            B = lam[:, None] * K                                                 # rows lam^(t-s) k_s
            S = B.t() @ V                                                        # (M, d) the state
            sv = torch.linalg.svdvals(lam.sqrt()[:, None] * K)
            pr = (sv.sum() ** 2 / (sv ** 2).sum()).item()
            G = B @ B.t()                                                        # (T, T)
            Vh = torch.linalg.solve(G + ridge * G.diagonal().mean() * torch.eye(G.size(0), device=G.device, dtype=G.dtype), B @ S)
            err = ((Vh - V).norm(dim=1) / V.norm(dim=1).clamp_min(1e-12)).cpu()
            age = t - torch.arange(t + 1)
            acc.setdefault(bi, []).append([pr] + [err[(age >= lo) & (age < hi)].mean().item() for lo, hi in ages])
        del blocks
        torch.cuda.empty_cache()
    return {bi: np.mean(v, 0).tolist() for bi, v in sorted(acc.items())}


@torch.no_grad()
def head_diversity(um, lm, rows, nwin=4, max_groups=16):
    """How different the read patterns of one block are: for research/vecw.py models (w of shape (M, H)) the implicit
    attention of each channel group, a_h(t,s) = lam^(t-s) sum_i r_ti r_(s-1)i / (w_ih + n_i(t)) (at most max_groups
    groups, evenly spaced), against the 8 softmax heads of each Llama layer: mean cosine between the rows of two
    different groups / heads for the same query (1 = one pattern), every 16th query from position 64."""
    def pair_cos(P):
        Pn = F.normalize(P, dim=-1)
        H = P.size(0)
        return float(np.mean([(Pn[i] * Pn[j]).sum(-1).mean().item() for i in range(H) for j in range(i + 1, H)]))
    out_u, out_l, share = {}, {}, {}
    for wi in range(nwin):
        x = rows[wi, :-1][None].cuda()
        T = x.size(1)
        t = torch.arange(T, device=x.device)
        causal = (t[:, None] >= t[None, :]).float()
        qsel = torch.arange(64, T, 16, device=x.device)
        h = um.tok_embeddings(x)
        for bi, layer in enumerate(um.layers):
            hn = layer.norm(h)
            u = layer.conv(hn.transpose(1, 2))[..., :T].transpose(1, 2)
            r = layer.code(u)[0].float()
            k = F.pad(r, (0, 0, 1, 0))[:-1]
            D = causal * torch.exp(-layer.log_rate.exp() * (t[:, None] - t[None, :]).clamp(min=0))
            n = D @ k
            w = layer._w()
            w = w[:, None] if w.dim() == 1 else w
            groups = torch.linspace(0, w.size(1) - 1, min(w.size(1), max_groups)).long().tolist()
            A = torch.stack([((r[qsel] / (w[:, j] + n[qsel])) @ k.t()) * D[qsel] for j in groups])
            if len(groups) > 1:
                out_u.setdefault(bi, []).append(pair_cos(A))
            share.setdefault(bi, []).append(A.sum(-1).mean(-1).tolist())
            h = layer(h)
        P = llama_attention(lm, x)
        for li in range(P.size(0)):
            out_l.setdefault(li, []).append(pair_cos(P[li][:, qsel]))
    return {"unified_group_cos": {b: float(np.mean(v)) for b, v in out_u.items()},
            "unified_group_share": {b: np.mean(v, 0).tolist() for b, v in share.items()},
            "llama_head_cos": {l: float(np.mean(v)) for l, v in out_l.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("unified")
    ap.add_argument("llama")
    ap.add_argument("--what", default="attention,gain,interv,redund")
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--out", default="outputs/research/evals/mechanism.json")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    um = load(args.unified)[0].float()
    lm = load(args.llama)[0].float()
    rows, _ = val_windows(2048, 1024, dataset="tinystories")
    rows = rows[torch.linspace(0, 2047, 256).long()]
    res = {}
    what = args.what.split(",")
    if "attention" in what:
        summary, counts = attention_analysis(um, lm, rows, args.windows)
        res["attention"] = {"summary": summary, "counts": counts, "dist_buckets": DIST}
        print("queries per distance bucket", counts)
        for k in sorted(summary):
            print(f"  {k:36s} " + " ".join(f"{v:7.4f}" for v in summary[k]), flush=True)
    if "gain" in what:
        ctxs, g = gain_analysis(um, lm, rows, max(args.windows, 128))
        res["gain"] = {"ctx": ctxs, **g}
        print("context   " + " ".join(f"{c:7d}" for c in ctxs))
        for name, l in g.items():
            print(f"{name:9s} " + " ".join(f"{v:7.4f}" for v in l) + "   gain " + " ".join(f"{l[0] - v:6.3f}" for v in l))
    if "gainx" in what:
        ctxs, g = gain_exact(um, lm, rows, 256)
        res["gain_exact"] = {"ctx": ctxs, **g}
        print("exact context C for every target (2048 targets)")
        print("context   " + " ".join(f"{c:7d}" for c in ctxs))
        for name, l in g.items():
            print(f"{name:9s} " + " ".join(f"{v:7.4f}" for v in l) + "   gain " + " ".join(f"{l[0] - v:6.3f}" for v in l))
    if "interv" in what:
        res["interventions"] = intervention_analysis(um, rows, min(args.windows, 32))
    if "redund" in what:
        rr = redundancy_analysis(um, rows, min(args.windows, 16))
        res["redundancy"] = rr
        for bi, (div, pcos, erank, nact) in rr.items():
            print(f"  block {bi}: content diversity {div:.3f}, evidence-profile cosine {pcos:.3f}, "
                  f"effective rank of read contents {erank:.1f} over {nact} cells")
    if "attention_strict" in what:
        summary, counts = attention_analysis(um, lm, rows, args.windows, strict=True)
        res["attention_strict"] = {"summary": summary, "counts": counts, "dist_buckets": DIST}
        print("strict induction queries per distance bucket", counts)
        for k in sorted(summary):
            print(f"  {k:36s} " + " ".join(f"{v:7.4f}" for v in summary[k]), flush=True)
    if "joint" in what:
        jc = joint_counterfactual(um, rows, min(args.windows, 16), strict="strict" in args.what)
        res["joint"] = jc
        for key, (hit, margin, chance) in jc.items():
            if "erank" in key or "static" in key:
                print(f"  block {key.split('|')[0]:>2s} {key.split('|')[1]:18s} effective rank {hit:.1f}")
            else:
                print(f"  block {key.split('|')[0]:>2s} {key.split('|')[1]:18s} copy-source top-1 {hit:.3f}  "
                      f"cosine margin {margin:+.3f}  (chance {chance:.3f})")
    if "meanhead" in what:
        res["meanhead"] = meanhead_analysis(lm, rows)
    if "capacity" in what:
        far = "far" in what
        res["capacity_far" if far else "capacity"] = c = capacity_analysis(
            um, lm, rows, min(args.windows, 32), t_buckets=((64, 256), (256, 1024)) if far else ((16, 64), (64, 256), (256, 1024)),
            min_back=64 if far else 0, max_back=1024 if far else 32)
        print("queries per t bucket", c["counts"], c["buckets"])
        for k, v in list(c["unified"].items()) + list(c["llama_best_head"].items()):
            print(f"  {k:24s} " + " ".join(f"{x:.3f}" for x in v), flush=True)
    if "coupling" in what:
        res["coupling"] = cp = coupling_analysis(um, rows)
        print("block: cos(mu, m) | |displaced static| |added context| |full static| | cos(displaced, added)")
        for bi, (c, ds, ad, fu, cd) in cp.items():
            print(f"  {bi}: {c:+.3f} | {ds:.3f} {ad:.3f} {fu:.3f} | {cd:+.3f}", flush=True)
    if "rank" in what:
        res["history_rank"] = hr = history_rank(um, rows)
        print("block: effective rank of the decayed write addresses | reconstruction error by age 0-15, 16-63, 64-255, 256+")
        for bi, v in hr.items():
            print(f"  {bi}: {v[0]:7.1f} | " + " ".join(f"{e:.3f}" for e in v[1:]), flush=True)
    if "hdist" in what:
        res["horizon_by_distance"] = horizon_by_distance(um, lm, rows, min(args.windows, 32))
    if "heads" in what:
        res["heads"] = head_diversity(um, lm, rows)
        print("group cosine by block", {b: round(v, 3) for b, v in res["heads"]["unified_group_cos"].items()})
        print("llama head cosine by layer", {l: round(v, 3) for l, v in res["heads"]["llama_head_cos"].items()})
    if "story" in what:
        res["story"] = story_example(um, lm)
    Path(args.out).write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
