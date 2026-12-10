"""research/vecw.py against float64 references.

  1. H = 1 of the token-by-token reference equals model.py's block (test_all.dense_mix), and a freshly installed
     model computes the same function as the model it was installed on;
  2. the kernels against the float64 reference: output and the gradients of r, z, w, mu, log lam, for H from 1 to d
     (both the per-cell and the per-element reciprocal paths);
  3. a whole tiny model with vecw installed: loss and the gradient of every parameter against a float64 model;
  4. (CUDA) the grouped quadratic path (kernel.py per group of channels, bf16 operands) against float64.

On CUDA by default; without a free GPU run on CPU through Triton's interpreter (small shapes):
  TRITON_INTERPRET=1 python research/test_vecw.py
"""
import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import vecw  # noqa: E402
from model import ModelArgs, UnifiedLM  # noqa: E402
from test_all import dense_mix, reference_forward  # noqa: E402

DEV = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
vecw.ALGO = "scan"           # tests 1-3: the scan kernels; test 4 switches to the quadratic path


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def inputs(B, T, M, D, H, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(B, T, M, generator=g) - 0.8                     # about 20% active, as a trained model
    a = F.relu(s) ** 2
    r = a / (0.3 + a.sum(-1, keepdim=True))
    z = torch.randn(B, T, D, generator=g)
    w = torch.rand(M, H, generator=g) * 6 + 0.3
    mu_t = torch.randn(M, D, generator=g) * 0.5
    lg = torch.tensor(-0.08)                                           # lam = 0.92
    return r, z, w, mu_t, lg


def run(fn, r, z, w, mu_t, lg, gy):
    xs = [x.detach().clone().requires_grad_() for x in (r, z, w, mu_t, lg)]
    y = fn(*xs)
    (y * gy).sum().backward()
    return [y.detach()] + [x.grad for x in xs]


def test_h1_is_model_py():
    torch.manual_seed(0)
    model = UnifiedLM(ModelArgs(dim=16, n_layers=1, hidden_dim=24, vocab_size=50, max_seq_len=32)).double()
    blk = model.layers[0]
    with torch.no_grad():
        blk.log_w.uniform_(-1, 2)
        blk.log_rate.fill_(-2.0)
        blk.mu.weight.normal_()
    x = torch.randn(2, 19, 16, dtype=torch.float64)
    h = blk.norm(x)
    u = blk.conv(h.transpose(1, 2))[..., :19].transpose(1, 2)
    r = blk.code(u)
    k = F.pad(r, (0, 0, 1, 0))[:, :-1]
    v = blk.val(h)
    want = dense_mix(blk, x, r, k, v)
    got = vecw.reference(r, v, blk._w()[:, None], blk.mu.weight.t(), -blk.log_rate.exp())
    e1 = rel(got, want)
    m2 = copy.deepcopy(model)
    vecw.install(m2, 4)
    tok = torch.randint(0, 50, (2, 19))
    want = reference_forward(model, tok, tok, dense_mix)[0]
    old = vecw.vecw_memory
    vecw.vecw_memory = vecw.reference          # installed model on the float64 reference path
    try:
        got = m2(tok, tok)
    finally:
        vecw.vecw_memory = old
    e2 = rel(got, want)
    print(f"H=1 reference vs model.py block: {e1:.1e};  installed (H=4) vs original model: {e2:.1e}")
    assert e1 < 1e-12 and e2 < 1e-12


def test_kernels():
    B, T, M, D = 2, 23, 40, 64
    for H in (1, 2, 16, 64):            # per-cell reciprocal (H = 1, 2: 32+ channels per group) and per-element
        r, z, w, mu_t, lg = inputs(B, T, M, D, H, seed=H)
        gy = torch.randn(B, T, D, generator=torch.Generator().manual_seed(7))
        ref = run(vecw.reference, *(x.double() for x in (r, z, w, mu_t, lg)), gy.double())
        new = run(vecw.vecw_memory, *(x.to(DEV) for x in (r, z, w, mu_t, lg)), gy.to(DEV))
        new[1], ref[1] = new[1] * (r.to(DEV) > 0), ref[1] * (r > 0)   # dr is only kept where r > 0 (relu^2 zeroes the rest)
        errs = {n: rel(a.cpu(), b) for n, a, b in zip(("y", "dr", "dz", "dw", "dmu", "dlog_lam"), new, ref)}
        print(f"H={H:3d} kernels vs fp64: " + "  ".join(f"{n} {e:.1e}" for n, e in errs.items()))
        assert max(errs.values()) < 1e-5, errs


def test_model():
    torch.manual_seed(1)
    model = UnifiedLM(ModelArgs(dim=64, n_layers=2, hidden_dim=40, vocab_size=97, max_seq_len=32))
    with torch.no_grad():
        for blk in model.layers:
            blk.val.weight.normal_(std=0.1)
            blk.log_rate.fill_(-2.5)
            blk.key.bias.fill_(-0.02)
    vecw.install(model, 16)
    with torch.no_grad():
        for blk in model.layers:
            blk.log_w.add_(torch.randn_like(blk.log_w))     # make every group differ
    ref = copy.deepcopy(model).double()
    model = model.to(DEV)
    tok = torch.randint(0, 97, (2, 21))
    model(tok[:, :-1].contiguous().to(DEV), tok[:, 1:].contiguous().to(DEV))
    model.last_loss.backward()
    old = vecw.vecw_memory
    vecw.vecw_memory = vecw.reference
    try:
        ref(tok[:, :-1].contiguous(), tok[:, 1:].contiguous())
    finally:
        vecw.vecw_memory = old
    ref.last_loss.backward()
    worst = max((rel(p.grad.cpu(), q.grad), n) for (n, p), q in zip(model.named_parameters(), ref.parameters()))
    print(f"tiny model, H=16: loss {model.last_loss.item():.6f} vs fp64 {ref.last_loss.item():.6f}; "
          f"worst parameter-gradient rel err {worst[0]:.1e} ({worst[1]})")
    assert abs(model.last_loss.item() - ref.last_loss.item()) < 1e-5 and worst[0] < 1e-4


def test_quadratic():
    B, T, M, D, H = 2, 300, 256, 128, 4
    g = torch.Generator().manual_seed(3)
    s = torch.randn(B, T, M, generator=g) - 0.8
    z, w = torch.randn(B, T, D, generator=g), torch.rand(M, H, generator=g) * 6 + 0.3
    mu, lg, eps = torch.randn(D, M, generator=g) * 0.5, torch.tensor(-0.05), torch.tensor(0.3)
    gy = torch.randn(B, T, D, generator=g)

    def ref(s, z, w, mu, lg):
        a = F.relu(s) ** 2
        return vecw.reference(a / (eps.double() + a.sum(-1, keepdim=True)), z, w, mu.t(), lg)
    out = []
    for fn, dev, dt in ((ref, "cpu", torch.float64), (lambda *a: vecw.grouped_quadratic(*a, eps.cuda()), "cuda", torch.float32)):
        xs = [x.to(dev, dt).requires_grad_() for x in (s, z, w, mu, lg)]
        y = fn(*xs)
        (y.float() * gy.to(dev, y.dtype)).sum().backward()
        out.append([y.detach().cpu()] + [x.grad.cpu() for x in xs])
    errs = {n: rel(a, b) for n, a, b in zip(("y", "ds", "dz", "dw", "dmu", "dlog_lam"), out[1], out[0])}
    print("grouped quadratic (bf16 operands) vs fp64: " + "  ".join(f"{n} {e:.1e}" for n, e in errs.items()))
    assert max(errs.values()) < 2e-2, errs


if __name__ == "__main__":
    test_h1_is_model_py()
    test_kernels()
    test_model()
    if DEV == "cuda":
        test_quadratic()
    print("ok")
