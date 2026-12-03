"""Loss and every parameter gradient of flash_v0 (recompute, chunk length, fused CE) against the plain model."""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import torch  # noqa: E402

import addressing  # noqa: E402
import flash_v0  # noqa: E402
import kernel  # noqa: E402
from model import ModelArgs, UnifiedLM  # noqa: E402


def compare(chunk, addr="relu2", dtype=torch.float32, T=512, M=200, d=64):
    torch.manual_seed(0)
    base = UnifiedLM(ModelArgs(dim=d, n_layers=3, hidden_dim=M, vocab_size=1000, max_seq_len=T)).cuda()
    with torch.no_grad():
        for l in base.layers:
            l.val.weight.normal_(std=0.05)
            l.log_rate.fill_(-3.0)
    addressing.install(base, addr)
    new = copy.deepcopy(base)
    flash_v0.install(new, recompute=True, chunk=None, fused_ce_chunk=300)
    x = torch.randint(0, 1000, (4, T), device="cuda")
    y = torch.randint(0, 1000, (4, T), device="cuda")
    out = {}
    kernel.CHUNK = 64
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        base(x, y)
    base.last_loss.backward()
    kernel.CHUNK = chunk
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        new(x, y)
    new.last_loss.backward()
    kernel.CHUNK = 64
    out["loss"] = abs(base.last_loss.item() - new.last_loss.item()) / abs(base.last_loss.item())
    for (n, p), (_, q) in zip(base.named_parameters(), new.named_parameters()):
        if p.grad is None:
            continue
        key = n.split(".", 2)[-1]
        out[key] = max(out.get(key, 0.0), ((p.grad - q.grad).norm() / p.grad.norm().clamp_min(1e-30)).item())
    return out


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    for chunk in (64, 128):
        for addr in ("relu2", "softmax"):
            for dt in (torch.float32, torch.bfloat16):
                r = compare(chunk, addr, dt)
                worst = max(r, key=r.get)
                print(f"chunk {chunk} {addr:7s} {str(dt)[6:]:8s} worst rel err {r[worst]:.1e} ({worst}); "
                      f"log_rate {r.get('log_rate', 0):.1e}, mu {r.get('mu.weight', 0):.1e}, key {r.get('key.weight', 0):.1e}")
