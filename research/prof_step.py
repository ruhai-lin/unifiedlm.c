"""
CUDA time of one compiled training step, by kernel group (torch.profiler): where the step time actually goes after
torch.compile's fusions. GEMMs are listed by input shapes so the address, static, value and LM-head products can be
told apart.

  python research/prof_step.py [--arch unified|llama2c] [--M 2048 --d 512 --L 10 --B 16]
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402


def group(name):
    n = name.lower()
    for key, label in (("_vecw_fwd", "vecw scan fwd"), ("_vecw_scan", "vecw scan bwd (forward re-scan)"),
                       ("_vecw_rev", "vecw scan bwd (reverse adjoint)"), ("_scores_kernel", "fast read: scores"), ("multi_tensor", "optimizer"), ("_apply_kernel", "fast read: apply"),
                       ("_fwd_stats", "stats fwd"), ("_bwd_stats", "stats bwd"), ("_la_", "fast read: chunked"),
                       ("flash", "attention (flash)"), ("fmha", "attention (flash)"), ("attention", "attention (flash)"),
                       ("gemm", "GEMM"), ("cutlass", "GEMM"), ("xmma", "GEMM"), ("ampere", "GEMM"), ("sm80", "GEMM"),
                       ("cublas", "GEMM"), ("adam", "optimizer"), ("multi_tensor", "optimizer"),
                       ("_fwd_fused", "address+stats fwd (fused)"), ("_bwd_fused", "address+stats bwd (fused)"),
                       ("_rowsum", "address row sums (fused)"), ("_ds_kernel", "address normalisation bwd (fused)"),
                       ("triton_", "fused elementwise / reductions (inductor)"), ("nll", "cross-entropy"),
                       ("softmax", "cross-entropy"), ("embedding", "embedding")):
        if key in n:
            return label
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="unified")
    ap.add_argument("--M", type=int, default=2048)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--L", type=int, default=10)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--wgroups", type=int, default=0, help="research/vecw.py: per-channel prior strength groups")
    ap.add_argument("--compile", type=int, default=1)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    V = 32000
    if args.arch == "unified":
        from model import ModelArgs, UnifiedLM
        m = UnifiedLM(ModelArgs(dim=args.d, n_layers=args.L, hidden_dim=args.M, vocab_size=V, max_seq_len=args.T))
        if args.wgroups:
            import vecw
            vecw.install(m, args.wgroups)
    else:
        from llama_model import ModelArgs, Transformer
        m = Transformer(ModelArgs(dim=args.d, n_layers=args.L, n_heads=args.d // 64, n_kv_heads=args.d // 64,
                                  vocab_size=V, multiple_of=32, max_seq_len=args.T))
    m = m.cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    f = torch.compile(m) if args.compile else m
    x = torch.randint(0, V, (args.B, args.T), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f(x, x)
        m.last_loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    for _ in range(4):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
        step()
        torch.cuda.synchronize()
    groups = defaultdict(float)
    kernels = defaultdict(float)
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            groups[group(e.name)] += e.device_time_total / 1000
            kernels[e.name[:110]] += e.device_time_total / 1000
    total = sum(groups.values())
    print(f"{args.arch} d={args.d} M={args.M} L={args.L} B={args.B} wgroups={args.wgroups}: CUDA time {total:.1f} ms per step, "
          f"{args.B * args.T / total * 1000:,.0f} tok/s, peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    for k, v in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"  {k:44s} {v:7.1f} ms  {100 * v / total:5.1f}%")
    print("top kernels:")
    for k, v in sorted(kernels.items(), key=lambda kv: -kv[1])[:18]:
        print(f"  {v:7.2f} ms  {k}")


if __name__ == "__main__":
    main()
