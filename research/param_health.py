"""
Health of a trained UnifiedLM, block by block: did every parameter learn something and differentiate, and is any
part of the block dead, saturated or collapsed? Weights against their initialisation, plus address statistics
from a float32 reference forward over a few validation windows (CPU is fine).

  python research/param_health.py <ckpt> [--windows 4] [--out json]

  weights     log w (spread across cells, at the clamp, moved from init log prior), forgetting horizon,
              null-slot mass eps, key row norms and thresholds, mu column norms and effective rank, value
              projection effective rank, conv taps (how much each lag is used)
  activity    cells active per token, cells never active (dead) or active on over half the tokens, how evenly the
              address mass is spread over cells (effective number of cells = exp(entropy) of mean usage), null
              mass, fast-memory share, and the norms of the static read, fast read and residual stream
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

from eval_windows import load as load_research  # noqa: E402
from train import val_windows  # noqa: E402


def erank(m):
    """effective rank exp(entropy) of the normalised singular values"""
    s = torch.linalg.svdvals(m.double())
    p = s / s.sum()
    return math.exp(-(p * p.clamp_min(1e-30).log()).sum().item())


def q(x, qs=(0.1, 0.5, 0.9)):
    return [round(v, 4) for v in torch.quantile(x.flatten().double(), torch.tensor(qs, dtype=torch.float64)).tolist()]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    model, c = load_research(a.ckpt, device="cpu")
    model = model.float()
    prior = math.log(c.get("prior", 4.0))
    rows, _ = val_windows(2048, c["seq_len"], dataset=c.get("dataset", "tinystories"))
    rows = rows[torch.linspace(0, 2047, a.windows).long()]
    res = {"ckpt": a.ckpt, "blocks": []}
    hs = [model.tok_embeddings(rows[i, :-1][None]) for i in range(a.windows)]
    for bi, layer in enumerate(model.layers):
        M, d = layer.mu.in_features, layer.mu.out_features
        lw = layer.log_w.detach()
        rate = layer.log_rate.exp().item()
        st = {"block": bi,
              "log_w": {"q10_50_90": q(lw), "cell_std": round(lw.std().item(), 3), "moved_from_init": round((lw - prior).abs().mean().item(), 3),
                        "at_clamp": round(((lw <= -7) | (lw >= 12)).float().mean().item(), 4)},
              "horizon": round(1 / rate, 1), "eps": round(layer.log_eps.clamp(-10, 10).exp().item(), 4),
              "key_row_norm": q(layer.key.weight.norm(dim=1)), "key_bias": q(layer.key.bias),
              "mu_col_norm": q(layer.mu.weight.norm(dim=0)), "mu_erank": round(erank(layer.mu.weight), 1),
              "val_erank": round(erank(layer.val.weight), 1), "val_norm": round(torch.linalg.matrix_norm(layer.val.weight, 2).item(), 3),
              "conv_tap_abs": [round(v, 4) for v in layer.conv.weight[:, 0, :].abs().mean(0).tolist()]}   # oldest .. current
        use, act, null, share, ns, nd, nh = [], [], [], [], [], [], []
        for wi in range(a.windows):
            h = hs[wi]
            T = h.size(1)
            hn = layer.norm(h)
            u = layer.conv(hn.transpose(1, 2))[..., :T].transpose(1, 2)
            r = layer.code(u)[0].float()
            k = F.pad(r, (0, 0, 1, 0))[:-1]
            t = torch.arange(T)
            D = (t[:, None] >= t[None, :]).float() * torch.exp(-rate * (t[:, None] - t[None, :]).clamp(min=0))
            n = D @ k
            w = layer._w()
            qr = r / (w + n)
            y_static = layer.mu((qr * w)[None])[0]
            y_dyn = ((qr @ k.t()) * D) @ layer.val(hn)[0].float()
            use.append((r > 0).float())
            act.append((r > 0).sum(-1).float())
            null.append(1 - r.sum(-1))
            share.append((r * n / (w + n)).sum(-1) / r.sum(-1).clamp_min(1e-12))
            ns.append(y_static.norm(dim=-1))
            nd.append(y_dyn.norm(dim=-1))
            nh.append(h[0].norm(dim=-1))
            hs[wi] = h + (y_static + y_dyn)[None]            # the block's output (dropout 0), float32 reference
        U = torch.cat(use).mean(0)                         # fraction of tokens each cell is active on
        mass = U / U.sum()
        st.update({"active_per_token": q(torch.cat(act)), "dead_cells": round((U == 0).float().mean().item(), 4),
                   "cells_over_half": round((U > 0.5).float().mean().item(), 4),
                   "effective_cells": round(math.exp(-(mass * mass.clamp_min(1e-30).log()).sum().item()), 1),
                   "usage_q10_50_90": q(U), "null_mass": round(torch.cat(null).mean().item(), 4),
                   "fast_share": round(torch.cat(share).mean().item(), 4),
                   "norm_static": round(torch.cat(ns).mean().item(), 3), "norm_fast": round(torch.cat(nd).mean().item(), 3),
                   "norm_residual_in": round(torch.cat(nh).mean().item(), 3)})
        res["blocks"].append(st)
        print(f"block {bi}: log w q10/50/90 {st['log_w']['q10_50_90']} std {st['log_w']['cell_std']} moved {st['log_w']['moved_from_init']} "
              f"clamp {st['log_w']['at_clamp']} | horizon {st['horizon']} eps {st['eps']} | key |k| {st['key_row_norm']} b {st['key_bias']} | "
              f"mu |col| {st['mu_col_norm']} erank {st['mu_erank']} | V erank {st['val_erank']} ||V|| {st['val_norm']} | conv taps {st['conv_tap_abs']}",
              flush=True)
        print(f"         active/token {st['active_per_token']} dead {st['dead_cells']} >half {st['cells_over_half']} effective cells "
              f"{st['effective_cells']} of {M} usage {st['usage_q10_50_90']} null {st['null_mass']} fast share {st['fast_share']} | "
              f"|static| {st['norm_static']} |fast| {st['norm_fast']} |residual in| {st['norm_residual_in']}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
