"""Throughput and peak memory of one training step: plain model vs flash_v0 options (d=288, 12 blocks, T=1024).

  python research/bench_v0.py <M> <micro_batch> <variant>    variant: base | recompute | recompute+ce | recompute+ce+c128
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import torch  # noqa: E402

import flash_v0  # noqa: E402
from model import ModelArgs, UnifiedLM  # noqa: E402

M, B, variant = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
torch.backends.cuda.matmul.allow_tf32 = True
m = UnifiedLM(ModelArgs(dim=288, n_layers=12, hidden_dim=M, vocab_size=32000, max_seq_len=1024)).cuda()
if variant != "base":
    flash_v0.install(m, recompute="recompute" in variant, chunk=128 if "c128" in variant else None,
                     fused_ce_chunk=8192 if "ce" in variant else 0)
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
fwd = torch.compile(m)
x = torch.randint(0, 32000, (B, 1024), device="cuda")


def step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fwd(x, x)
    m.last_loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


try:
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 5
    print(f"M={M} B={B} {variant}: {B * 1024 / dt:,.0f} tok/s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
except torch.OutOfMemoryError:
    print(f"M={M} B={B} {variant}: OOM")
