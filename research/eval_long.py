"""Loss by position on windows longer than training (length extrapolation), kernel forward, for UnifiedLM and
llama2.c checkpoints alike (Llama's RoPE tables are extended to the window length).
  python research/eval_long.py <ckpt> [--T 4096] [--windows 32] [--dataset tinystories]"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from eval_full import load  # noqa: E402
from train import val_windows  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--T", type=int, default=4096)
p.add_argument("--windows", type=int, default=32)
p.add_argument("--dataset", default="tinystories")
a = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
m, T0, kind = load(a.ckpt)
if hasattr(m, "freqs_cos"):                        # llama2.c: RoPE for positions past the training length
    from llama_model import precompute_freqs_cis
    fc, fs = precompute_freqs_cis(m.params.dim // m.params.n_heads, a.T)
    m.freqs_cos, m.freqs_sin = fc.cuda(), fs.cuda()
rows, _ = val_windows(a.windows, a.T, dataset=a.dataset)
edges = [e for e in (0, 256, 1024, 2048, 4096, 8192, 16384) if e < a.T] + [a.T]
tot = torch.zeros(len(edges) - 1)
with torch.no_grad(), torch.autocast("cuda", enabled=False):
    for i in range(0, len(rows), 2):
        b = rows[i:i + 2].cuda()
        x, y = b[:, :-1].contiguous(), b[:, 1:].contiguous()
        l = F.cross_entropy(m(x, y).float().flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        for j in range(len(edges) - 1):
            tot[j] += l[:, edges[j]:edges[j + 1]].mean().item() * len(b)
tot /= len(rows)
print(Path(a.ckpt).parent.name, f"(trained at {T0})", " ".join(f"[{edges[j]}-{edges[j+1]}) {tot[j]:.4f}" for j in range(len(edges) - 1)))
