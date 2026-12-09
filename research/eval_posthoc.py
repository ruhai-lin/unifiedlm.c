"""
Post-hoc measurements on a research/train.py checkpoint, without changing the model (FP32 reference forward).

  * dense validation loss on fixed windows;
  * loss@A: every block keeps only the A cells with the largest address weight, applied to the read address,
    the write address or both, with or without renormalising the kept weights by 1 / (1 - dropped mass);
  * address concentration A_90 / A_99 per block;
  * document-boundary probe: loss on tokens that follow a BOS inside a window, with the fast memory as trained
    (evidence crosses the boundary) and with evidence from before the BOS removed.

  python research/eval_posthoc.py outputs/research/<run>/ckpt_001907.pt [--windows 64]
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
from model import ModelArgs, UnifiedLM  # noqa: E402
from train import val_windows  # noqa: E402


def truncate(r, A, renorm):
    if A is None or A >= r.size(-1):
        return r
    top = r.topk(A, dim=-1)
    kept = torch.zeros_like(r).scatter(-1, top.indices, top.values)
    if renorm:
        dropped = (r.sum(-1, keepdim=True) - kept.sum(-1, keepdim=True)).clamp(min=0)
        kept = kept / (1 - dropped).clamp_min(1e-6)
    return kept


@torch.no_grad()
def forward(model, x, read_A=None, write_A=None, renorm=True, doc_reset=False):
    T = x.size(1)
    h = model.tok_embeddings(x)
    t = torch.arange(T, device=x.device)
    causal = (t[:, None] >= t[None, :]).float()
    if doc_reset:   # evidence written before the latest BOS at or before t does not reach t
        doc = (x == 1).long().cumsum(-1)
        same = (doc[:, :, None] == doc[:, None, :]).float()
    for layer in model.layers:
        hn = layer.norm(h)
        u = layer.conv(hn.transpose(1, 2))[..., :T].transpose(1, 2)
        r = layer.code(u).float()
        rr, rw = truncate(r, read_A, renorm), truncate(r, write_A, renorm)
        k = F.pad(rw, (0, 0, 1, 0))[:, :-1]
        D = causal * torch.exp(-layer.log_rate.exp() * (t[:, None] - t[None, :]).clamp(min=0))
        D = D.expand(x.size(0), T, T) * same if doc_reset else D
        w = layer._w()
        q = rr / (w + D @ k)
        y = layer.mu(q * w) + ((q @ k.transpose(1, 2)) * D) @ layer.val(hn).float()
        h = h + y
    return model.output(model.norm(h)).float()


def nll(logits, y, mask=None):
    l = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
    return (l * mask).sum().item() / mask.sum().item() if mask is not None else l.mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--windows", type=int, default=64)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--A", default="16,32,64,128,256")
    p.add_argument("--only", default=None, help="comma-separated setting names to run (default: all)")
    p.add_argument("--tag", default="posthoc", help="output: <ckpt>.<tag>.json, with per-window losses")
    args = p.parse_args()
    ck = torch.load(args.ckpt, map_location="cuda")
    cfg = ck["config"]
    model = UnifiedLM(ModelArgs(dim=cfg["dim"], n_layers=cfg["n_layers"], hidden_dim=cfg["hidden_dim"], vocab_size=32000,
                                max_seq_len=cfg["seq_len"], prior=cfg["prior"])).cuda()
    addressing.install(model, cfg["addressing"])
    model.load_state_dict(ck["model"])
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _ = val_windows(cfg["final_eval_windows"], cfg["seq_len"], dataset=cfg.get("dataset", "fineweb"))
    rows = rows[torch.linspace(0, len(rows) - 1, args.windows).long()]
    As = [int(a) for a in args.A.split(",")]
    settings = [("dense", None, None, True, False), ("dense+doc_reset", None, None, True, True)]
    for A in As:
        settings += [(f"both@{A}", A, A, True, False), (f"read@{A}", A, None, True, False),
                     (f"write@{A}", None, A, True, False), (f"both@{A}-norenorm", A, A, False, False)]
    if args.only:
        keep = set(args.only.split(","))
        settings = [s_ for s_ in settings if s_[0] in keep]
    res = {}
    for name, ra, wa, rn, dr in settings:
        tot, tot_after, n_b = 0.0, 0.0, 0
        per_window = []
        for i in range(0, len(rows), args.batch):
            a = rows[i:i + args.batch].cuda()
            x, y = a[:, :-1].contiguous(), a[:, 1:].contiguous()
            logits = forward(model, x, ra, wa, rn, dr)
            tot += nll(logits, y) * len(a)
            per_window += F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y).mean(1).tolist()
            after = ((x == 1).long().cumsum(-1) > 0).float()   # tokens at or after the first BOS in the window
            if after.sum() > 0:
                tot_after += nll(logits, y, after) * len(a)
                n_b += len(a)
        res[name] = {"loss": tot / len(rows), "loss_after_bos": tot_after / max(n_b, 1), "per_window": per_window}
        print(f"{name:22s} loss {res[name]['loss']:.4f}  after-BOS {res[name]['loss_after_bos']:.4f}", flush=True)
    out = Path(args.ckpt).with_suffix(f".{args.tag}.json")
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
