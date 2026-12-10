"""
Per-window validation loss of any research/train.py checkpoint (unified, static, llama, gdn), FP32, on the same
windows as eval_posthoc.py --windows N, so that compare_windows.py can pair runs of different architectures.
Also the loss by position inside the window.

  python research/eval_windows.py outputs/research/<run>/ckpt_XXXXXX.pt [--windows 256]
  -> <ckpt>.windows.json  {"dense": {"loss", "per_window"}, "by_position": {...}}
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from train import val_windows  # noqa: E402

EDGES = (0, 64, 256, 512, 1024)


def load(ckpt, device="cuda"):
    ck = torch.load(ckpt, map_location="cpu")
    c = ck["config"]
    if c.get("arch", "unified") in ("unified", "static"):
        import addressing
        import forgetting
        from model import ModelArgs, UnifiedLM
        model = UnifiedLM(ModelArgs(dim=c["dim"], n_layers=c["n_layers"], hidden_dim=c["hidden_dim"], vocab_size=32000,
                                    max_seq_len=c["seq_len"], prior=c["prior"]))
        addressing.install(model, c["addressing"], c.get("tau0", 4.0), c.get("beta0", 3.8))
        forgetting.install(model, c.get("forgetting", "block"), c.get("cell_param", "beta"), c.get("h_min", 4.0),
                           c.get("h_max"), c.get("seed", 1337), c.get("block_h0"))
        if c.get("wgroups"):
            import vecw
            vecw.install(model, c["wgroups"])
        if c.get("arch") == "static":
            import ablations
            ablations.install_static(model)
    else:
        import baselines
        model, _, _ = baselines.build(c["arch"], c["hidden_dim"], c["dim"], c["n_layers"], 32000, c["seq_len"])
    state = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    model.load_state_dict(state)
    return model.to(device).eval(), c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--windows", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    model, c = load(args.ckpt)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _ = val_windows(c["final_eval_windows"], c["seq_len"], dataset=c.get("dataset", "fineweb"))
    rows = rows[torch.linspace(0, len(rows) - 1, args.windows).long()]
    per_window, pos = [], torch.zeros(c["seq_len"])
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for i in range(0, len(rows), args.batch):
            a = rows[i:i + args.batch].cuda()
            x, y = a[:, :-1].contiguous(), a[:, 1:].contiguous()
            l = F.cross_entropy(model(x, y).float().flatten(0, 1), y.flatten(), reduction="none").view_as(y)
            per_window += l.mean(1).tolist()
            pos += l.sum(0).cpu()
    pos /= len(rows)
    res = {"dense": {"loss": sum(per_window) / len(per_window), "per_window": per_window},
           "by_position": {f"{EDGES[j]}-{EDGES[j + 1]}": pos[EDGES[j]:EDGES[j + 1]].mean().item()
                           for j in range(len(EDGES) - 1)}}
    print(f"{Path(args.ckpt).parent.name}: loss {res['dense']['loss']:.4f} by position "
          + " ".join(f"[{k}) {v:.4f}" for k, v in res["by_position"].items()), flush=True)
    Path(args.ckpt).with_suffix(".windows.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
