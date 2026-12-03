import sys, math, torch, torch.nn.functional as F
sys.path[:0] = ['.']
from model import UnifiedLM, ModelArgs, _hi
torch.manual_seed(0)
d, L, V, T, B = 288, 12, 32000, 1024, 4
def stats(M, mode, key_std, null_logit=0.0):
    m = UnifiedLM(ModelArgs(dim=d, n_layers=L, hidden_dim=M, vocab_size=V, max_seq_len=T)).cuda()
    for l in m.layers:
        torch.nn.init.normal_(l.key.weight, std=key_std)
    if mode == 'softmax':
        def code(self, u):
            s = _hi(self.key(u))
            beta = torch.full_like(s[..., :1], null_logit)
            return torch.softmax(torch.cat([s, beta], -1), -1)[..., :-1]
        import types
        for l in m.layers: l.code = types.MethodType(code, l)
    x = torch.randint(0, V, (B, T), device='cuda')
    out = {}
    h = m.tok_embeddings(x)
    rs = []
    for i, l in enumerate(m.layers):
        hn = l.norm(h); u = l.conv(hn.transpose(1, 2))[..., :T].transpose(1, 2)
        s = _hi(l.key(u)); r = l.code(u)
        rs.append((s.std().item(), r))
        h = l(h)
    s_std, r = rs[0]
    mass = r.sum(-1)
    pr = (mass ** 2 / (r ** 2).sum(-1)).mean().item()
    ent = (-(r / mass[..., None]).clamp_min(1e-30).log().mul(r / mass[..., None]).sum(-1)).mean().item()
    # key gradient scale (block 0) under next-token loss with random targets
    m(x, torch.randint(0, V, (B, T), device='cuda')); m.last_loss.backward()
    g = m.layers[0].key.weight.grad.norm().item() / m.layers[0].key.weight.norm().item()
    gmu = m.layers[0].mu.weight.grad.norm().item()
    return dict(score_std=round(s_std, 3), null_mass=round(1 - mass.mean().item(), 4), write_mass=round(mass.mean().item(), 4),
                participation=round(pr), participation_frac=round(pr / M, 3), entropy_nats=round(ent, 2), max_entropy=round(math.log(M), 2),
                key_grad_rel=f"{g:.1e}", mu_grad=f"{gmu:.1e}")
for M in (1024, 4096):
    for mode, ks in (('relu2', 0.02), ('softmax', 0.02), ('softmax', 0.079)):
        print(M, mode, ks, stats(M, mode, ks))
