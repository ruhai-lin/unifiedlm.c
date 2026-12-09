"""
GPU recurrent decoding for a batch of sequences, UnifiedLM and llama2.c's Transformer side by side (v1, PyTorch).

UnifiedLM keeps per block and sequence the fast evidence S (M x d), n (M) and the step tau of the last write; a
step writes r_{t-1} (x) v_t into the cells of the previous address's support and reads the current support:

    y = sum_{a: r_a > 0} r_a / (w_a + lam^(t - tau_a) n_a) * (w_a mu_a + lam^(t - tau_a) S_a)

exactly the dense recurrence (model.UnifiedBlock.step), touching only the addressed cells ("sparse"); "dense"
updates every cell every step like the reference. The Transformer keeps a K/V cache and attends with SDPA.

  python research/infer_gpu.py outputs/research/<run>/ckpt_XXXXXX.pt [--check] [--bench]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def rmsnorm(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


class UnifiedDecoder:
    def __init__(self, model, batch, mode="sparse", dtype=torch.float32):
        p = model.params
        self.m, self.B, self.mode, self.dtype = model, batch, mode, dtype
        self.d, self.M, self.L = p.dim, p.hidden_dim, p.n_layers
        dev = model.tok_embeddings.weight.device
        self.blk = []
        for layer in model.layers:
            w = layer._w().detach().float()
            self.blk.append({
                "norm": layer.norm.weight.detach().to(dtype), "conv": layer.conv.weight.detach()[:, 0, :].to(dtype),
                "K": layer.key.weight.detach().to(dtype), "b": layer.key.bias.detach().to(dtype),
                "Wv": layer.val.weight.detach().to(dtype), "w": w,
                "wmu": (layer.mu.weight.detach().float() * w).t().contiguous().to(dtype),   # (M, d) cell-major
                "mu": layer.mu.weight.detach().to(dtype),
                "lam": torch.exp(-layer.log_rate.detach().float().exp()),
                "eps": layer.log_eps.detach().float().clamp(-10, 10).exp()})
        self.E = model.tok_embeddings.weight.detach().to(dtype)
        self.fnorm = model.norm.weight.detach().to(dtype)
        kw = model.layers[0].conv.kernel_size[0] - 1
        B, M, d, L = batch, self.M, self.d, self.L
        self.buf = torch.zeros(L, B, d, kw, device=dev, dtype=dtype)
        self.r_prev = torch.zeros(L, B, M, device=dev, dtype=torch.float32)
        if mode == "sparse":
            self.S = torch.zeros(L, B, M, d, device=dev, dtype=dtype)
            self.n = torch.zeros(L, B, M, device=dev, dtype=torch.float32)
            self.tau = torch.full((L, B, M), -1, device=dev, dtype=torch.int64)
        else:
            self.U = torch.stack([bk["wmu"].t().float().expand(B, d, M).clone() for bk in self.blk])   # (L,B,d,M)
            self.c = torch.stack([bk["w"].expand(B, M).clone() for bk in self.blk])
        self.t = 0

    @torch.no_grad()
    def step(self, tokens):
        x = self.E[tokens]
        for li, bk in enumerate(self.blk):
            h = rmsnorm(x, bk["norm"])
            win = torch.cat([self.buf[li], h[:, :, None]], dim=-1)
            u = (win * bk["conv"]).sum(-1)
            self.buf[li] = win[:, :, 1:]
            a = torch.relu(u @ bk["K"].t() + bk["b"]).float().square()
            r = a / (bk["eps"] + a.sum(-1, keepdim=True))
            v = h @ bk["Wv"].t()
            lam, rp = bk["lam"], self.r_prev[li]
            if self.mode == "dense":
                self.U[li] = lam * self.U[li] + (1 - lam) * bk["wmu"].t().float() + v.float()[:, :, None] * rp[:, None, :]
                self.c[li] = lam * self.c[li] + (1 - lam) * bk["w"] + rp
                y = (self.U[li] @ (r / self.c[li])[:, :, None]).squeeze(-1).to(self.dtype)
            else:
                S, n, tau = self.S[li], self.n[li], self.tau[li]
                bi, ai = torch.nonzero(rp > 0, as_tuple=True)                        # write r_{t-1} (x) v_t
                dk = torch.where(tau[bi, ai] >= 0, lam ** (self.t - tau[bi, ai]).float(), torch.zeros((), device=x.device))
                S[bi, ai] = (dk[:, None] * S[bi, ai].float() + rp[bi, ai, None] * v[bi].float()).to(self.dtype)
                n[bi, ai] = dk * n[bi, ai] + rp[bi, ai]
                tau[bi, ai] = self.t
                bj, aj = torch.nonzero(r > 0, as_tuple=True)                         # read the current support
                dk2 = torch.where(tau[bj, aj] >= 0, lam ** (self.t - tau[bj, aj]).float(), torch.zeros((), device=x.device))
                coef = r[bj, aj] / (bk["w"][aj] + dk2 * n[bj, aj])
                rows = coef[:, None] * (bk["wmu"][aj].float() + dk2[:, None] * S[bj, aj].float())
                y = torch.zeros(self.B, self.d, device=x.device, dtype=torch.float32).index_add_(0, bj, rows).to(self.dtype)
            self.r_prev[li] = r
            x = x + y
        self.t += 1
        return rmsnorm(x, self.fnorm) @ self.E.t()


class LlamaDecoder:
    def __init__(self, model, batch, max_len, dtype=torch.float32):
        self.m, self.B, self.dtype = model, batch, dtype
        p = model.params
        self.H, self.hd = p.n_heads, p.dim // p.n_heads
        dev = model.tok_embeddings.weight.device
        self.k = torch.zeros(p.n_layers, batch, self.H, max_len, self.hd, device=dev, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.t = 0
        self.m = model.to(dtype)

    @torch.no_grad()
    def step(self, tokens):
        m, t = self.m, self.t
        x = m.tok_embeddings(tokens)[:, None, :]
        fc, fs = m.freqs_cos[t:t + 1], m.freqs_sin[t:t + 1]
        from llama_model import apply_rotary_emb
        for li, layer in enumerate(m.layers):
            at = layer.attention
            h = layer.attention_norm(x)
            q = at.wq(h).view(self.B, 1, self.H, self.hd)
            k = at.wk(h).view(self.B, 1, self.H, self.hd)
            v = at.wv(h).view(self.B, 1, self.H, self.hd)
            q, k = apply_rotary_emb(q, k, fc, fs)
            self.k[li, :, :, t] = k[:, 0]
            self.v[li, :, :, t] = v[:, 0]
            o = F.scaled_dot_product_attention(q.transpose(1, 2), self.k[li, :, :, :t + 1], self.v[li, :, :, :t + 1])
            x = x + at.wo(o.transpose(1, 2).reshape(self.B, 1, -1))
            x = x + layer.feed_forward(layer.ffn_norm(x))
        self.t += 1
        return m.output(m.norm(x))[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--llama", default="", help="llama2.c checkpoint to benchmark alongside")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--batches", default="1,8,32,128")
    ap.add_argument("--steps", type=int, default=256)
    args = ap.parse_args()
    from eval_windows import load
    model, c = load(args.ckpt)
    model = model.float()
    if args.check:   # the decoders against model.forward_recurrent, FP32
        torch.backends.cuda.matmul.allow_tf32 = False
        from train import val_windows
        rows, _ = val_windows(4, 128, dataset=c.get("dataset", "fineweb"))
        x = rows[:, :-1].cuda()
        ref = model.forward_recurrent(x)   # the dense FP32 recurrence (what run.c computes)
        for mode in ("dense", "sparse"):
            dec = UnifiedDecoder(model, x.size(0), mode)
            out = torch.stack([dec.step(x[:, t]) for t in range(x.size(1))], 1)
            print(f"{mode} decode vs forward_recurrent: max |dlogit| {(out - ref).abs().max().item():.2e}, "
                  f"relative {((out - ref).norm() / ref.norm()).item():.2e}")
    if args.bench:
        torch.backends.cuda.matmul.allow_tf32 = True
        lm = None
        if args.llama:
            from eval_full import load as load_full
            lm = load_full(args.llama)[0].float()
        for B in [int(b) for b in args.batches.split(",")]:
            tok = torch.randint(0, 32000, (B,), device="cuda")
            res = []
            for name, mk in (("unified sparse", lambda: UnifiedDecoder(model, B, "sparse", torch.bfloat16)),
                             ("unified dense", lambda: UnifiedDecoder(model, B, "dense", torch.bfloat16)),
                             ("llama kv-cache", (lambda: LlamaDecoder(lm, B, args.steps + 8, torch.bfloat16)) if lm else None)):
                if mk is None or (name == "unified dense" and B > 32):
                    continue
                dec = mk()
                for _ in range(4):
                    dec.step(tok)
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(args.steps):
                    dec.step(tok)
                torch.cuda.synchronize()
                res.append(f"{name} {B * args.steps / (time.time() - t0):,.0f} tok/s")
                del dec
                torch.cuda.empty_cache()
            print(f"batch {B}, {args.steps} steps: " + ", ".join(res), flush=True)


if __name__ == "__main__":
    main()
