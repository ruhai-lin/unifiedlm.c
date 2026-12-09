"""Loss by position on windows longer than training (length extrapolation), kernel forward.
  python research/eval_long.py <ckpt> [--T 4096] [--windows 32]"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import addressing  # noqa: E402
import forgetting  # noqa: E402
from model import ModelArgs, UnifiedLM  # noqa: E402
from train import val_windows  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--T", type=int, default=4096)
p.add_argument("--windows", type=int, default=32)
a = p.parse_args()
ck = torch.load(a.ckpt, map_location="cuda")
c = ck["config"]
m = UnifiedLM(ModelArgs(dim=c["dim"], n_layers=c["n_layers"], hidden_dim=c["hidden_dim"], vocab_size=32000,
                        max_seq_len=c["seq_len"], prior=c["prior"])).cuda()
addressing.install(m, c["addressing"])
forgetting.install(m, c.get("forgetting", "block"), c.get("cell_param", "beta"), c.get("h_min", 4.0), c.get("h_max"))
m.load_state_dict(ck["model"])
m.eval()
rows, _ = val_windows(a.windows, a.T, dataset=c.get("dataset", "fineweb"))
edges = [0, 256, 1024, 2048, a.T]
tot = torch.zeros(len(edges) - 1)
with torch.no_grad():
    for i in range(0, len(rows), 2):
        b = rows[i:i + 2].cuda()
        x, y = b[:, :-1].contiguous(), b[:, 1:].contiguous()
        l = F.cross_entropy(m(x, y).float().flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        for j in range(len(edges) - 1):
            tot[j] += l[:, edges[j]:edges[j + 1]].mean().item() * len(b)
tot /= len(rows)
print(Path(a.ckpt).parent.name, " ".join(f"[{edges[j]}-{edges[j+1]}) {tot[j]:.4f}" for j in range(len(edges) - 1)))
