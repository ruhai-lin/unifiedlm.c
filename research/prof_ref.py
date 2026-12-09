"""
Where the training time of one UnifiedLM block goes, at a given shape (default: the reference architecture,
d=512, M=2048, T=1024, B=16), against llama2.c's Transformer layer at the same width. Every component is timed
forward + backward in isolation (BF16 autocast, CUDA events), then the whole compiled model for one optimizer step.

  python research/prof_ref.py [--d 512 --M 2048 --L 10 --B 16 --T 1024]

Components of a UnifiedLM block:
  address   u -> r = relu(K u + b)^2 / (eps + sum)          (B,T,d) -> (B,T,M)
  memory    kernel.unified_memory(r, v, g, w) -> q, fast    fast read (quadratic, and chunked for comparison)
                                                            + evidence statistics (Triton)
  static    (q * w) @ mu^T                                  (B,T,M) -> (B,T,d)
  value     W_v h
  quad      the fast read as ((q k^T) * D) v with cuBLAS    exact alternative to the chunked kernel's output
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kernel import unified_memory  # noqa: E402
from model import ModelArgs, UnifiedLM  # noqa: E402


def timed(fn, n=10, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def fb(f, *inputs):
    """forward + backward of f(*inputs) with a random cotangent, inputs require grad"""
    def run():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = f(*inputs)
        outs = out if isinstance(out, tuple) else (out,)
        torch.autograd.backward([o.float() for o in outs], [torch.ones_like(o, dtype=torch.float32) for o in outs])
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--M", type=int, default=2048)
    ap.add_argument("--L", type=int, default=10)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--V", type=int, default=32000)
    args = ap.parse_args()
    d, M, B, T, V = args.d, args.M, args.B, args.T, args.V
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    blk = UnifiedLM(ModelArgs(dim=d, n_layers=1, hidden_dim=M, vocab_size=V, max_seq_len=T)).layers[0].to(dev)
    blk.log_rate.data.fill_(-4.85)   # horizon 128
    x = torch.randn(B, T, d, device=dev, requires_grad=True)
    u = torch.randn(B, T, d, device=dev, requires_grad=True)
    with torch.no_grad():
        r0 = blk.code(u).float()
    r = r0.clone().requires_grad_()
    q = (r0 / 4).bfloat16().requires_grad_()
    v = torch.randn(B, T, d, device=dev, requires_grad=True)
    w = blk._w().detach()
    g = (-blk.log_rate.exp()).detach().reshape(1)
    density = (r0 > 0).float().mean().item()

    rows = {}
    rows["address (K u, relu^2, normalize)"] = timed(fb(lambda u_: blk.code(u_), u))
    import kernel
    kernel.FAST_READ = "quadratic"
    rows["memory (quadratic fast read + stats)"] = timed(fb(lambda r_, v_: unified_memory(r_, v_, g, w), r, v))
    kernel.FAST_READ = "chunked"
    rows["  alt: memory, chunked fast read + stats"] = timed(fb(lambda r_, v_: unified_memory(r_, v_, g, w), r, v))
    rows["static ((q w) mu^T)"] = timed(fb(lambda q_: blk.mu(q_ * w), q))
    rows["value (W_v h)"] = timed(fb(lambda h_: blk.val(h_), x))
    rows["norm + conv"] = timed(fb(lambda x_: blk.conv(blk.norm(x_).transpose(1, 2))[..., :T].transpose(1, 2), x))
    t_ = torch.arange(T, device=dev)
    D = ((t_[:, None] >= t_[None, :]).float() * torch.exp(g * (t_[:, None] - t_[None, :]).clamp(min=0))).bfloat16()
    k = F.pad(q.detach(), (0, 0, 1, 0))[:, :-1].clone().requires_grad_()
    rows["  alt: quadratic fast read ((q k^T) D) v"] = timed(fb(lambda q_, k_, v_: ((q_ @ k_.transpose(1, 2)) * D) @ v_, q, k, v))
    emb = torch.nn.Embedding(V, d).to(dev)
    tgt = torch.randint(0, V, (B, T), device=dev)
    rows["LM head + cross-entropy (once per model)"] = timed(
        fb(lambda h_: F.cross_entropy(F.linear(h_, emb.weight).flatten(0, 1).float(), tgt.flatten()), x), n=5)

    # llama2.c layer at the same width
    from llama_model import ModelArgs as LArgs, Transformer
    lay = Transformer(LArgs(dim=d, n_layers=1, n_heads=d // 64, n_kv_heads=d // 64, vocab_size=V, multiple_of=32,
                            max_seq_len=T)).to(dev)
    fc, fs = lay.freqs_cos[:T], lay.freqs_sin[:T]
    L0 = lay.layers[0]
    rows["  llama layer: attention (SDPA) incl. norm"] = timed(fb(lambda x_: L0.attention(L0.attention_norm(x_), fc, fs), x))
    rows["  llama layer: SwiGLU FFN incl. norm"] = timed(fb(lambda x_: L0.feed_forward(L0.ffn_norm(x_)), x))

    print(f"shape d={d} M={M} B={B} T={T}; address density {density:.3f} (random init)")
    blk_total = sum(v_ for k_, v_ in rows.items() if not k_.startswith(" ") and "LM head" not in k_)
    for k_, v_ in rows.items():
        share = "" if k_.startswith(" ") or "LM head" in k_ else f"  {100 * v_ / blk_total:4.1f}% of block"
        print(f"{k_:46s} {v_:7.2f} ms fwd+bwd{share}")
    print(f"{'UnifiedLM block, components summed':46s} {blk_total:7.2f} ms")

    # the whole model, compiled, one optimizer step (fast read in quadratic form, then chunked)
    mkU = lambda: UnifiedLM(ModelArgs(dim=d, n_layers=args.L, hidden_dim=M, vocab_size=V, max_seq_len=T))  # noqa: E731
    for name, mk in (("UnifiedLM fused quadratic", mkU), ("UnifiedLM quadratic", mkU), ("UnifiedLM chunked", mkU),
                     ("llama2.c 8 layers", lambda: Transformer(LArgs(dim=d, n_layers=8, n_heads=d // 64,
                                                                     n_kv_heads=d // 64, vocab_size=V, multiple_of=32,
                                                                     max_seq_len=T)))):
        kernel.FAST_READ = "chunked" if "chunked" in name else "quadratic"
        kernel.FUSED = "fused" in name
        m = mk().to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
        f = torch.compile(m)
        xt = torch.randint(0, V, (B, T), device=dev)

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f(xt, xt)
            m.last_loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        ms = timed(step, n=5)
        print(f"{name + ' full step (compiled)':46s} {ms:7.2f} ms, {B * T / ms * 1000:,.0f} tok/s")
        del m, opt, f
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
