"""
Full validation loss on TinyStories, the same for llama2.c's official checkpoints and ours: every chunk llama2.c's
val loader can produce (shard 0, chunks of T+1 tokens starting at multiples of T, the last partial one dropped),
FP32 without TF32. llama2.c reports the mean over 100 random batches of these chunks; this is the mean over all of
them. Per-chunk losses are saved next to the result for paired comparisons (compare_windows.py-style).

  python research/eval_full.py /path/to/stories42M.pt              # llama2.c checkpoint (has "model_args")
  python research/eval_full.py outputs/research/<run>/ckpt_XXXXXX.pt  # research/train.py checkpoint
  -> <ckpt>.full.json and <ckpt>.full.npy (per-chunk mean loss); --out to write elsewhere
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from train import DATASETS  # noqa: E402


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "model_args" in ck:   # llama2.c
        from llama_model import ModelArgs, Transformer
        a = ck["model_args"]
        model = Transformer(ModelArgs(dim=a["dim"], n_layers=a["n_layers"], n_heads=a["n_heads"],
                                      n_kv_heads=a.get("n_kv_heads", a["n_heads"]), vocab_size=a["vocab_size"],
                                      multiple_of=a.get("multiple_of", 32), max_seq_len=a["max_seq_len"]))
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
        return model.cuda().eval(), a["max_seq_len"], "llama2.c"
    from eval_windows import load as load_research
    model, c = load_research(path)
    return model, c["seq_len"], c.get("arch", "unified")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--T", type=int, default=0, help="chunk length (default: the model's max_seq_len)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_chunks", type=int, default=0, help="evaluate only the first N chunks (quick checks)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    model, T0, kind = load(args.ckpt)
    T = args.T or T0
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data_dir, val_index, _ = DATASETS["tinystories"]
    shard = sorted(Path(data_dir).glob("*.bin"))[val_index]
    m = np.memmap(shard, dtype=np.uint16, mode="r")
    n = len(m) // T - 1
    if args.max_chunks:
        n = min(n, args.max_chunks)
    per_chunk = np.zeros(n, dtype=np.float64)
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for i in range(0, n, args.batch):
            ks = range(i, min(n, i + args.batch))
            a = torch.from_numpy(np.stack([m[k * T:k * T + T + 1].astype(np.int64) for k in ks])).cuda()
            x, y = a[:, :-1].contiguous(), a[:, 1:].contiguous()
            logits = model(x, y).float()
            l = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
            per_chunk[i:i + len(ks)] = l.mean(1).double().cpu().numpy()
    res = {"ckpt": str(args.ckpt), "kind": kind, "params": sum(p.numel() for p in model.parameters()),
           "val_shard": str(shard), "T": T, "chunks": n, "tokens": n * T, "val_loss": float(per_chunk.mean()),
           "seconds": time.time() - t0}
    out = Path(args.out) if args.out else Path(args.ckpt).with_suffix(".full.json")
    out.write_text(json.dumps(res, indent=1) + "\n")
    np.save(out.with_suffix(".npy"), per_chunk)
    print(f"{args.ckpt}: {kind}, {res['params']:,} params, T={T}, {n} chunks ({n * T:,} tokens): "
          f"val loss {res['val_loss']:.4f} ({res['seconds']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
