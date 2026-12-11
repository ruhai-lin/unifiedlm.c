"""
Controlled new-association retrieval on TinyStories-style text: K fresh bindings "Name had a COLOR OBJECT.", then
`distance` tokens of validation text, then a query, and the model's choice among the K colours of the story.

  query "copy"        "Name had a"        the cue repeats the binding's own prefix (a three-token cue)
  query "possessive"  "Name's OBJECT was" a different phrasing of the same relation
  query "pair"        bindings "Name OBJECT." and the cue "Name": one-token key, one-token value, the plain
                      associative-recall form (the answer is the object, chosen among the K objects)

Names, colours and objects are all single Llama-2 tokens, so every story of a cell has exactly the same length and
the same layout; only which names, colours and objects, which binding is queried, and the filler text change.

  python research/probe_bindings.py <ckpt> [<ckpt> ...] [--trials 96] [--out json]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sentencepiece import SentencePieceProcessor  # noqa: E402

from eval_full import load  # noqa: E402
from train import DATASETS  # noqa: E402

NAMES = ("Tom Sam Ben Max Lucy Tim Anna Jack Sue Bob Amy Kate Joe Mark Jane Ann Dan Mike Lisa Emma Leo Rose Bill Nick Kim "
         "Billy Mary Peter John").split()
COLORS = "red blue green yellow orange black white brown gray gold".split()
OBJECTS = "ball hat box car doll cup book bag boat drum bear dog cat fish bird".split()


def build(sp, filler_src, K, distance, kind, trials, seed):
    """token rows (trials, L), the candidate colour ids (trials, K) and the index of the right one"""
    rng = np.random.default_rng(seed)
    rows, cands, right = [], [], []
    for _ in range(trials):
        names = rng.choice(NAMES, K, replace=False)
        colors = rng.choice(COLORS, min(K, len(COLORS)), replace=False) if kind != "pair" else [None] * K
        objs = rng.choice(OBJECTS, K, replace=False)
        j = rng.integers(K)
        ids = [1] + sp.encode("Once upon a time,")
        for n, c, o in zip(names, colors, objs):
            ids += sp.encode(f"{n} {o}." if kind == "pair" else f"{n} had a {c} {o}.")
        if distance:
            start = rng.integers(len(filler_src) - 4 * distance)
            span = filler_src[start:start + 4 * distance]
            span = span[span != 1][:distance]                       # no story boundaries inside the filler
            ids += span.tolist() + sp.encode(".")
        q = {"copy": f"{names[j]} had a", "possessive": f"{names[j]}'s {objs[j]} was", "pair": f"{names[j]}"}[kind]
        ids += sp.encode(q)
        rows.append(ids)
        cands.append([sp.encode(c)[0] for c in (objs if kind == "pair" else colors)])
        right.append(j)
    L = {len(r) for r in rows}
    assert len(L) == 1, L
    return torch.tensor(rows), torch.tensor(cands), torch.tensor(right)


@torch.no_grad()
def score(model, rows, cands, right, batch=32):
    hit, lp = [], []
    for i in range(0, len(rows), batch):
        x = rows[i:i + batch].cuda()
        logits = model(x, x).float()[:, -1]                       # targets given -> logits at every position
        logp = logits.log_softmax(-1)
        c = cands[i:i + batch].cuda()
        sub = logp.gather(1, c)
        r = right[i:i + batch].cuda()
        hit.append((sub.argmax(1) == r).float().cpu())
        lp.append(sub.gather(1, r[:, None])[:, 0].cpu())
    return torch.cat(hit).mean().item(), torch.cat(lp).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--trials", type=int, default=96)
    ap.add_argument("--Ks", default="1,2,4,8")
    ap.add_argument("--distances", default="0,100,300,700")
    ap.add_argument("--kinds", default="copy,possessive")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    sp = SentencePieceProcessor(model_file=str(ROOT / "tokenizer.model"))
    data_dir, val_index, _ = DATASETS["tinystories"]
    shard = sorted(Path(data_dir).glob("*.bin"))[val_index]
    filler_src = np.memmap(shard, dtype=np.uint16, mode="r")[:5_000_000].astype(np.int64)
    Ks = [int(k) for k in a.Ks.split(",")]
    dists = [int(d) for d in a.distances.split(",")]
    res = {}
    for ck in a.ckpts:
        model = load(ck)[0]
        name = Path(ck).parent.name
        res[name] = {}
        for kind in a.kinds.split(","):
            line = []
            for K in Ks:
                for d in dists:
                    rows, cands, right = build(sp, filler_src, K, d, kind, a.trials, seed=1000 * K + d)
                    acc, lp = score(model, rows, cands, right)
                    res[name][f"{kind}|K{K}|d{d}"] = {"acc": acc, "logp": lp}
                    line.append(f"K{K}/d{d} {acc:.2f}")
            print(f"{name:45s} {kind:10s} " + "  ".join(line), flush=True)
        del model
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
