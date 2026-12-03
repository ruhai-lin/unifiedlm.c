import sys, time, torch, torch.nn.functional as F
sys.path[:0] = ['.']
from model import UnifiedLM, ModelArgs
from torch.profiler import profile, ProfilerActivity
torch.backends.cuda.matmul.allow_tf32 = True
B, T, d, L, V = int(sys.argv[2]), 1024, 288, 12, 32000
M = int(sys.argv[1])
m = UnifiedLM(ModelArgs(dim=d, n_layers=L, hidden_dim=M, vocab_size=V, max_seq_len=T)).cuda()
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
fwd = torch.compile(m) if len(sys.argv) > 3 and sys.argv[3] == 'compile' else m
x = torch.randint(0, V, (B, T), device='cuda')
def step():
    with torch.autocast('cuda', dtype=torch.bfloat16):
        fwd(x, x)
    m.last_loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
for _ in range(3): step()
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
t0 = time.time(); n = 5
for _ in range(n): step()
torch.cuda.synchronize(); dt = (time.time() - t0) / n
print(f"M={M} B={B}: {dt*1000:.0f} ms/step, {B*T/dt:,.0f} tok/s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB, params {sum(p.numel() for p in m.parameters())/1e6:.1f}M")
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    step(); torch.cuda.synchronize()
tot = {}
for e in prof.key_averages():
    k = e.key
    name = ('la_state' if '_la_state' in k else 'la_attn' if '_la_attn' in k else 'la_out' if '_la_out' in k else
            'fwd_stats' if '_fwd_stats' in k else 'bwd_stats' if '_bwd_stats' in k else
            'gemm' if ('gemm' in k.lower() or 'cutlass' in k.lower() or 'sm80' in k.lower() or 'ampere' in k.lower()) else
            'softmax/CE' if ('softmax' in k.lower() or 'nll' in k.lower() or 'cross' in k.lower() or 'log_softmax' in k.lower()) else
            'adam' if 'adam' in k.lower() else 'elementwise/other')
    tot[name] = tot.get(name, 0) + e.device_time_total
s = sum(tot.values())
top = sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:8]
print('  top kernels:', '; '.join(f"{e.key[:60]} {e.device_time_total/s*100:.0f}%" for e in top))
print('  CUDA time share:', ', '.join(f"{k} {v/s*100:.0f}%" for k, v in sorted(tot.items(), key=lambda kv: -kv[1])))
