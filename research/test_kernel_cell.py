"""research/kernel_cell.py against a float64 dense reference with per-cell decay, and against kernel.py for a
shared decay: outputs and gradients of r, v, g (per cell), w."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import torch  # noqa: E402

import kernel  # noqa: E402
import kernel_cell  # noqa: E402


def reference(r, v, g, w):
    """float64 dense form with per-cell decay g (M,)."""
    B, T, M = r.shape
    t = torch.arange(T, device=r.device, dtype=r.dtype)
    lag = (t[:, None] - t[None, :])
    Lam = torch.where(lag >= 0, torch.exp(g[:, None, None] * lag.clamp(min=0)), torch.zeros((), dtype=r.dtype, device=r.device))  # (M,T,T)
    k = torch.nn.functional.pad(r, (0, 0, 1, 0))[:, :-1]
    n = torch.einsum("its,bsi->bti", Lam, k)
    q = r / (w + n)
    A = torch.einsum("bti,bsi,its->bts", q, k, Lam)
    return q, A @ v


def grads(fn, r, v, g, w, dq, do):
    r, v, g, w = [x.detach().clone().requires_grad_() for x in (r, v, g, w)]
    q, fast = fn(r, v, g, w)
    ((q * dq).sum() + (fast * do).sum()).backward()
    return q.detach(), fast.detach(), r.grad, v.grad, g.grad, w.grad


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    B, T, M, D = 2, 300, 96, 64
    r = torch.rand(B, T, M, device="cuda") ** 4
    r = r / (1 + r.sum(-1, keepdim=True))
    v = torch.randn(B, T, D, device="cuda")
    w = torch.rand(M, device="cuda") * 4 + 0.5
    dq, do = torch.randn(B, T, M, device="cuda"), torch.randn(B, T, D, device="cuda")
    names = ["q", "fast", "dr", "dv", "dg", "dw"]
    # per-cell decay, horizons from ~1.6 to ~1000 tokens
    g = -torch.exp(torch.empty(M, device="cuda").uniform_(-7, -0.5))
    ref = grads(reference, *(x.double() for x in (r, v, g, w)), dq.double(), do.double())
    new = grads(kernel_cell.unified_memory, r, v, g, w, dq, do)
    print("per-cell vs fp64:", {n: f"{rel(a, b):.1e}" for n, a, b in zip(names, new, ref)})
    # shared decay: kernel_cell with a scalar must match kernel.py
    gs = torch.tensor(-0.02, device="cuda")
    old = grads(kernel.unified_memory, r, v, gs, w, dq, do)
    new = grads(kernel_cell.unified_memory, r, v, gs, w, dq, do)
    ref = grads(reference, *(x.double() for x in (r, v, gs.expand(M), w)), dq.double(), do.double())
    print("shared, cell vs kernel.py:", {n: f"{rel(a, b):.1e}" for n, a, b in zip(names, new, old)})
    print("shared, kernel.py vs fp64 (dg summed):", f"{abs(old[4].item() - ref[4].sum().item()) / abs(ref[4].sum().item()):.1e}",
          " kernel_cell vs fp64:", f"{abs(new[4].item() - ref[4].sum().item()) / abs(ref[4].sum().item()):.1e}")
