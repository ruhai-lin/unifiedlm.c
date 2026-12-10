"""
research/vecw.py's scan kernels at the training shape (B=16, T=1024, M=2048, d=512): a float64 check at a real
width first, then forward and backward times for H = 1, 4, 512 over a few tile shapes. H = 1 is also timed with
kernel.py's quadratic form plus the static GEMM, which computes the same function with tensor cores.

  python research/bench_vecw.py [--B 16 --T 1024] [--check 1]
"""
import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import kernel  # noqa: E402
import vecw  # noqa: E402


def make(B, T, M, D, H, seed=0, dtype=torch.float32):
    g = torch.Generator(device="cuda").manual_seed(seed)
    s = torch.randn(B, T, M, device="cuda", generator=g) - 1.35      # about 9% of cells active, as after training
    a = F.relu(s) ** 2
    r = (a / (0.3 + a.sum(-1, keepdim=True))).to(dtype)
    z = torch.randn(B, T, D, device="cuda", generator=g).to(dtype)
    w = (torch.rand(M, H, device="cuda", generator=g) * 6 + 0.3).to(dtype)
    mu_t = (torch.randn(M, D, device="cuda", generator=g) * 0.5).to(dtype)
    lg = torch.tensor(-1 / 64, device="cuda", dtype=dtype)
    return r, z, w, mu_t, lg


def timed(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def check(T=128, M=2048, D=512):
    for H in (4, 512):
        r, z, w, mu_t, lg = make(1, T, M, D, H, seed=H)
        gy = torch.randn(1, T, D, device="cuda")
        out = []
        for fn, dt in ((vecw.reference, torch.float64), (vecw.vecw_memory, torch.float32)):
            xs = [x.to(dt).detach().requires_grad_() for x in (r, z, w, mu_t, lg)]
            y = fn(*xs)
            (y * gy.to(dt)).sum().backward()
            grads = [x.grad for x in xs]
            grads[0] = grads[0] * (r > 0)
            out.append([y.detach()] + grads)
            del xs, y
        errs = [((a.double() - b).norm() / b.norm()).item() for a, b in zip(out[1], out[0])]
        print(f"check H={H} (T={T}, M={M}, d={D}) vs fp64: " +
              "  ".join(f"{n} {e:.1e}" for n, e in zip(("y", "dr", "dz", "dw", "dmu", "dlog_lam"), errs)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--M", type=int, default=2048)
    ap.add_argument("--D", type=int, default=512)
    ap.add_argument("--check", type=int, default=1)
    args = ap.parse_args()
    B, T, M, D = args.B, args.T, args.M, args.D
    if args.check:
        check()
    tiles = {"fwd": [(64, 32, 4), (128, 32, 4), (128, 32, 8), (64, 64, 4), (128, 64, 8), (256, 32, 8)],
             "scan": [(64, 32, 4), (32, 32, 4), (64, 16, 4), (64, 32, 8), (128, 32, 8)],
             "rev": [(64, 32, 4), (128, 32, 4), (128, 32, 8), (64, 64, 4), (128, 64, 8)]}
    default = dict(vecw.TILES)
    for H in (1, 4, 512):
        r, z, w, mu_t, lg = make(B, T, M, D, H)
        gy = torch.randn(B, T, D, device="cuda")
        print(f"--- H={H} (B={B}, T={T}, M={M}, d={D})", flush=True)
        best = {}
        for which in ("fwd", "scan", "rev"):
            res = []
            for cfg in tiles[which]:
                vecw.TILES.update(default)
                vecw.TILES[which] = cfg
                xs = [x.detach().requires_grad_() for x in (r, z, w, mu_t, lg)]
                if which == "fwd":
                    ms = timed(lambda: vecw.vecw_memory(*xs))
                else:
                    y = vecw.vecw_memory(*xs)
                    ctx_fn = y.grad_fn
                    ms = timed(lambda: ctx_fn.apply(gy))      # both backward kernels; the other one at default tiles
                res.append((ms, cfg))
                print(f"  {which:4s} tiles {cfg}: {ms:7.2f} ms" + ("  (fwd + rev at default)" if which == "scan" else
                                                                    "  (scan at default)" if which == "rev" else ""),
                      flush=True)
            best[which] = min(res)[1]
        vecw.TILES.update(best)
        xs = [x.detach().requires_grad_() for x in (r, z, w, mu_t, lg)]
        f = timed(lambda: vecw.vecw_memory(*xs))
        y = vecw.vecw_memory(*xs)
        bwd = timed(lambda: y.grad_fn.apply(gy))
        print(f"  best {best}: forward {f:.2f} ms, backward {bwd:.2f} ms, total {f + bwd:.2f} ms per block "
              f"({B * T / (f + bwd) * 1000:,.0f} token-blocks/s)", flush=True)
        if H == 1:
            rq = r.detach().requires_grad_()
            zq, wq = z.detach().to(torch.bfloat16).requires_grad_(), w[:, 0].detach().requires_grad_()
            mq, gq = mu_t.detach().requires_grad_(), lg.detach().requires_grad_()

            def quad():
                q, fast = kernel.unified_memory(rq, zq, gq, wq)
                return (q * wq) @ mq + fast.float()
            fq = timed(quad)
            yq = quad()
            bq = timed(lambda: torch.autograd.grad(yq, (rq, zq, wq, mq, gq), gy, retain_graph=True))
            print(f"  kernel.py quadratic + static GEMM (same function): forward {fq:.2f} ms, backward {bq:.2f} ms",
                  flush=True)
        vecw.TILES.update(default)


if __name__ == "__main__":
    main()
