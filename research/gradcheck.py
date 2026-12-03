import sys, copy, torch, torch.nn.functional as F
sys.path[:0] = ['.', 'scripts']
from model import UnifiedLM, ModelArgs
from test_all import reference_forward, chunked, kernel_vs_reference
from babylm import eval_windows
torch.backends.cuda.matmul.allow_tf32 = False
print("tiny test (fp32):", {k: f"{v:.1e}" for k, v in kernel_vs_reference().items() if 'rate' in k or k in ('loss',)})
print("tiny test (bf16):", {k: f"{v:.1e}" for k, v in kernel_vs_reference(dtype=torch.bfloat16).items() if 'rate' in k or k in ('loss',)})
# trained 30M BabyLM checkpoint, realistic sizes
ck = torch.load('outputs/babylm/unified30m-lr1e-3-s1337/ckpt/chck_40M.pt')
args = ModelArgs(dim=512, n_layers=16, hidden_dim=1056, vocab_size=16384, max_seq_len=512)
m = UnifiedLM(args).cuda(); m.load_state_dict(ck['model'])
ref = copy.deepcopy(m).double()
rows = eval_windows('data/babylm2026', 'dev', max_windows=4).cuda()
x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
for dt in (torch.float32, torch.bfloat16):
    m.zero_grad()
    with torch.autocast('cuda', dtype=dt, enabled=dt != torch.float32):
        m(x, y)
    m.last_loss.backward()
    if dt == torch.float32:
        ref.zero_grad()
        _, loss = reference_forward(ref, x, y, chunked(64)); loss.backward()
    print(f"--- trained 30M, kernel {dt}: loss kernel {m.last_loss.item():.6f} ref {loss.item():.6f}")
    for i, (l, lr_) in enumerate(zip(m.layers, ref.layers)):
        gk, gr = l.log_rate.grad.item(), lr_.log_rate.grad.item()
        ge, gre = l.log_eps.grad.item(), lr_.log_eps.grad.item()
        gw = (l.log_w.grad.double() - lr_.log_w.grad).norm().item() / lr_.log_w.grad.norm().item()
        if i % 3 == 0 or i == 15:
            print(f"b{i:2d} dlog_rate kernel {gk:+.3e} ref {gr:+.3e} | dlog_eps {ge:+.2e}/{gre:+.2e} | log_w rel err {gw:.1e}")
