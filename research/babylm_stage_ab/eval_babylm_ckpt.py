"""Full FP32 dev/test NLL of one saved BabyLM checkpoint (scripts/train_babylm.py layout), plus a causality check.

  python scripts/eval_babylm_ckpt.py outputs/babylm/unified30m-lr1e-2-s1337 chck_70M
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import torch  # noqa: E402

from babylm import eval_nll, eval_windows, load_manifest  # noqa: E402
from train_babylm import build_model, unified_reference  # noqa: E402

run, name = Path(sys.argv[1]), sys.argv[2]
ck = torch.load(run / "ckpt" / f"{name}.pt", map_location="cuda")
args = type("A", (), ck["args"])
model = build_model(args).cuda()
model.load_state_dict(ck["model"])
model.eval()
torch.backends.cuda.matmul.allow_tf32 = False
fwd = (lambda x: unified_reference(model, x)) if args.arch == "unified" else (lambda x: model(x, x))

# causality: changing token j must not change logits before j
with torch.no_grad():
    x = eval_windows(args.data_dir, "dev", max_windows=2)[:, :-1].contiguous().cuda()
    x2 = x.clone()
    x2[:, 300] = (x2[:, 300] + 7) % args.vocab_size
    a, b = fwd(x), fwd(x2)
    leak = (a[:, :300] - b[:, :300]).abs().max().item()
    moved = (a[:, 300:] - b[:, 300:]).abs().max().item()

manifest = load_manifest(args.data_dir)
out = {"run": run.name, "ckpt": name, "causal_leak": leak, "changed_after": moved}
with torch.no_grad():
    for split in ("dev", "test"):
        nll, n = eval_nll(fwd, args.data_dir, split)
        out[f"{split}_nll"] = nll
        out[f"{split}_bits_per_word"] = nll * manifest["splits"][split]["tokens_per_word"] / math.log(2)
(run / f"eval_{name}.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
