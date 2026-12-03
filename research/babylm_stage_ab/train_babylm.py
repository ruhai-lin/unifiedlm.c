"""
BabyLM 2026 Strict-Small trainer for UnifiedLM and the Llama baseline (stage A of the first BabyLM run).

Same budget and protocol as SSM_IMC_NATURE/scripts/train_babylm.py, so dev/test NLL are comparable with the
GDN / GDN-Bit / HGRN-Bit 30M runs: batch 32 x 512, 10 epochs (100M words), AdamW (0.9, 0.95), wd 0.1,
warmup 500 then cosine to 0, grad clip 1, bf16 autocast. Dev NLL on 2,048 windows after every epoch;
at the end, full dev and test NLL in FP32 (for UnifiedLM through the pure PyTorch quadratic form, since the
Triton kernel multiplies in bf16).

UnifiedLM diagnostics after every epoch (fixed 16 dev windows, FP32 reference forward), per block:
  lam/horizon      1 / (1 - lambda) in tokens; log_rate grad is logged with the train loss (dead forgetting)
  fast/share       mean over tokens of sum_a r_a n_a / (w_a + n_a) / sum_a r_a (how much the read is context)
  fast/off_delta   loss with every fast write removed minus normal loss (model-wide)
  slots/dead       fraction of slots whose largest r over the batch is < 1e-3
  slots/active     participation ratio (sum r)^2 / sum r^2 per token
  slots/null       1 - sum_a r_a (mass on the implicit empty slot)
  w/median, w/at_bound

  python scripts/train_babylm.py --arch unified --lr 3e-3 --out_dir outputs/babylm/unified30m-lr3e-3-s1337 --wandb
  python scripts/train_babylm.py --arch llama   --lr 3e-3 --out_dir outputs/babylm/llama30m-lr3e-3-s1337 --wandb
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from babylm import MAX_EPOCHS, EpochStream, eval_nll, eval_windows, load_manifest  # noqa: E402


def build_model(args):
    if args.arch == "densetopk":
        from model_pk import build_dense_topk
        return build_dense_topk(args.dim, args.n_layers, args.hidden_dim, args.pk_k, args.vocab_size, args.seq_len, args.prior,
                                args.key_rank)
    if args.arch == "pk":
        from model_pk import build
        return build(args.dim, args.n_layers, args.pk_m, args.pk_k, args.pk_dk, args.vocab_size, args.seq_len, args.prior,
                     args.pk_sub_std, args.pk_log_eps, args.pk_levels, args.pk_heads, args.pk_qnorm)
    if args.arch != "llama":
        from model import ModelArgs, UnifiedLM
        return UnifiedLM(ModelArgs(dim=args.dim, n_layers=args.n_layers, hidden_dim=args.hidden_dim,
                                   vocab_size=args.vocab_size, max_seq_len=args.seq_len, prior=args.prior))
    from llama_model import ModelArgs, Transformer
    return Transformer(ModelArgs(dim=args.dim, n_layers=args.n_layers, n_heads=args.n_heads,
                                 hidden_dim=args.hidden_dim, vocab_size=args.vocab_size, max_seq_len=args.seq_len))


# ---- UnifiedLM in FP32 through the quadratic form (test_all.dense_mix), with per-block statistics ----
def unified_reference(model, tokens, fast=True, stats=None):
    h = model.tok_embeddings(tokens)
    T = tokens.size(1)
    t = torch.arange(T, device=tokens.device)
    for i, layer in enumerate(model.layers):
        hn = layer.norm(h)
        u = layer.conv(hn.transpose(1, 2))[..., :T].transpose(1, 2)
        r = layer.code(u).float()
        if fast:
            k = F.pad(r, (0, 0, 1, 0))[:, :-1]
            D = (t[:, None] >= t[None, :]).float() * torch.exp(-layer.log_rate.exp() * (t[:, None] - t[None, :]).clamp(min=0))
            w = layer._w()
            n = D @ k
            q = r / (w + n)
            y = layer.mu(q * w) + ((q @ k.transpose(1, 2)) * D) @ layer.val(hn).float()
            if stats is not None:
                mass = r.sum(-1)
                rate = layer.log_rate.exp().item()
                stats[f"lam/horizon_b{i}"] = 1.0 / -math.expm1(-rate)
                stats[f"fast/share_b{i}"] = ((r * n / (w + n)).sum(-1) / mass.clamp_min(1e-9)).mean().item()
                stats[f"slots/dead_b{i}"] = (r.amax((0, 1)) < 1e-3).float().mean().item()
                stats[f"slots/active_b{i}"] = (mass.square() / r.square().sum(-1).clamp_min(1e-12)).mean().item()
                stats[f"slots/null_b{i}"] = (1 - mass).mean().item()
                stats[f"w/median_b{i}"] = w.median().item()
                lw = layer.log_w.detach()
                stats[f"w/at_bound_b{i}"] = ((lw <= -6.99) | (lw >= 11.99)).float().mean().item()
        else:
            y = layer.mu(r)
        h = h + y
    return model.output(model.norm(h))


@torch.no_grad()
def unified_diagnostics(model, rows):
    stats = {}
    x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    loss_on = F.cross_entropy(unified_reference(model, x, True, stats).flatten(0, 1), y.flatten()).item()
    loss_off = F.cross_entropy(unified_reference(model, x, False).flatten(0, 1), y.flatten()).item()
    stats["fast/off_delta"] = loss_off - loss_on
    for key in ("lam/horizon", "fast/share", "slots/dead", "slots/active", "slots/null"):
        vals = [v for k, v in stats.items() if k.startswith(key + "_b")]
        stats[key + "_mean"] = sum(vals) / len(vals)
    return stats


@torch.no_grad()
def sparse_diagnostics(model, rows, M):
    """Fraction of the M cells addressed anywhere in the diagnostic batch, per block, and forgetting horizons."""
    x = rows[:, :-1].contiguous()
    model(x, x)
    stats = {}
    for i, layer in enumerate(model.layers):
        stats[f"cells/used_b{i}"] = layer.last_cells.unique().numel() / M
        stats[f"lam/horizon_b{i}"] = 1.0 / -math.expm1(-layer.log_rate.exp().item())
    for key in ("cells/used", "lam/horizon"):
        vals = [v for k, v in stats.items() if k.startswith(key + "_b")]
        stats[key + "_mean"] = sum(vals) / len(vals)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["unified", "pk", "densetopk", "llama"], required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--data_dir", default="data/babylm2026")
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--n_layers", type=int, default=None, help="default: 16 blocks (unified), 8 layers (llama)")
    p.add_argument("--hidden_dim", type=int, default=None, help="default: 1056 slots (unified), FFN 1024 (llama)")
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--prior", type=float, default=4.0)
    p.add_argument("--pk_m", type=int, default=12, help="sub-keys per level; m^3 cells per block")
    p.add_argument("--pk_k", type=int, default=16, help="cells opened per token")
    p.add_argument("--pk_dk", type=int, default=192)
    p.add_argument("--pk_levels", type=int, default=3)
    p.add_argument("--pk_heads", type=int, default=1)
    p.add_argument("--pk_qnorm", type=int, default=0)
    p.add_argument("--key_rank", type=int, default=0, help="densetopk: query rank (0 = full)")
    p.add_argument("--anneal_k_to", type=int, default=0,
                   help="densetopk: open cells k shrinks geometrically from M to this value over --anneal_frac of training")
    p.add_argument("--anneal_frac", type=float, default=0.6)
    p.add_argument("--sparse", action="store_true", help="run k-sparse addresses over touched cells only")
    p.add_argument("--static", action="store_true", help="with --sparse: fast store off, PKM-style gathered read")
    p.add_argument("--no_fast", action="store_true")
    p.add_argument("--pk_sub_std", type=float, default=1.0)
    p.add_argument("--pk_log_eps", type=float, default=0.0)
    p.add_argument("--epochs", type=float, default=MAX_EPOCHS)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--epoch_eval_windows", type=int, default=2048)
    p.add_argument("--save_words", default="1,2,3,4,5,6,7,8,9,10,20,30,40,50,60,70,80,90,100")
    p.add_argument("--max_steps", type=int, default=None, help="stop early (smoke tests)")
    p.add_argument("--final_eval_windows", type=int, default=None, help="default: whole split")
    p.add_argument("--compile", type=int, default=1)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_entity", default="rlin50-university-of-california")
    p.add_argument("--wandb_project", default="unifiedlm")
    p.add_argument("--wandb_group", default=None)
    args = p.parse_args()
    if args.n_layers is None:
        args.n_layers = 16 if args.arch != "llama" else 8
    if args.hidden_dim is None:
        args.hidden_dim = {"unified": 1056, "densetopk": 1056, "llama": 1024, "pk": args.pk_m ** args.pk_levels}[args.arch]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        print(f"{out} already finished, skipping")
        return
    manifest = load_manifest(args.data_dir)
    args.vocab_size = 16384
    bos = manifest["bos_id"]
    train_info = manifest["splits"]["train"]
    words_per_token = train_info["words"] / train_info["tokens"]

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"
    model = build_model(args).to(device)
    if args.sparse:
        import model_sparse
        (model_sparse.enable_static if args.static else model_sparse.enable)(model)
    if args.no_fast:   # ablation: nothing is written into the fast store
        for layer in model.layers:
            layer.val.weight.requires_grad_(False)
            layer.val.weight.zero_()
    n_params = sum(p.numel() for p in model.parameters())
    stream = EpochStream(args.data_dir, "train", seed=args.seed, seq_len=args.seq_len, bos_id=bos)
    steps_per_epoch = stream.steps_per_epoch(args.batch_size)
    steps = int(round(args.epochs * steps_per_epoch))
    tokens_per_step = args.batch_size * args.seq_len
    words_at = lambda s: s * tokens_per_step * words_per_token  # noqa: E731
    assert words_at(steps) <= MAX_EPOCHS * train_info["words"] * 1.0001, "budget exceeds 100M words"
    pending = sorted(int(w) for w in args.save_words.split(",") if w.strip())
    pending = [m for m in pending if m * 1e6 <= words_at(steps) + tokens_per_step * words_per_token]
    if args.max_steps:
        steps = min(steps, args.max_steps)

    optimizer = model.configure_optimizers(args.weight_decay, args.lr, (args.beta1, args.beta2), "cuda")
    train_model = torch.compile(model) if args.compile else model
    diag_rows = eval_windows(args.data_dir, "dev", max_windows=16, bos_id=bos).to(device)
    config = {**vars(args), "params": n_params, "steps": steps, "steps_per_epoch": steps_per_epoch}
    (out / "args.json").write_text(json.dumps(config, indent=1) + "\n")
    log = open(out / "train.log", "a")
    metrics = open(out / "metrics.jsonl", "a")
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(entity=args.wandb_entity, project=args.wandb_project, group=args.wandb_group or ("babylm2026-stageB" if args.arch == "pk" else "babylm2026-stageA"),
                         name=out.name, config=config, dir=str(out))

    def emit(msg, **row):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        if row:
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            if run is not None:
                run.log(row, step=row["step"])

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = min(1.0, (step - args.warmup) / max(1, steps - args.warmup))
        return 0.5 * args.lr * (1 + math.cos(math.pi * progress))

    def _full_logits(x):
        return model(x, x)   # with targets the model returns logits for every position

    emit(f"{args.arch}: {n_params:,} params, lr {args.lr}, {steps} steps ({steps_per_epoch}/epoch, "
         f"{tokens_per_step} tokens/step, {words_at(steps) / 1e6:.1f}M words)")
    model.train()
    t0 = time.time()
    diverged = False
    done = 0
    for step in range(steps):
        for g in optimizer.param_groups:
            g["lr"] = lr_at(step)
        if args.anneal_k_to:
            M = args.hidden_dim
            frac = min(1.0, step / (args.anneal_frac * steps))
            kt = max(args.anneal_k_to, M * (args.anneal_k_to / M) ** frac)
            kt = max(args.anneal_k_to, 2 ** round(math.log2(kt)))   # few distinct k: few recompiles
            for layer in model.layers:
                layer.key.k = kt if kt < M - 1 else 0
        batch = stream.batch(args.batch_size, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            train_model(batch[:, :-1].contiguous(), batch[:, 1:].contiguous())
            loss = model.last_loss
        loss.backward()
        done = step + 1
        lam_grads = None
        if done % args.log_interval == 0 and args.arch != "llama":
            lam_grads = [l.log_rate.grad.abs().item() if l.log_rate.grad is not None else 0.0 for l in model.layers]
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        words = words_at(done)
        if done % args.log_interval == 0:
            train_loss = loss.item()
            dt = (time.time() - t0) / args.log_interval
            t0 = time.time()
            row = dict(step=done, words=words, train_loss=train_loss, lr=lr_at(step), grad_norm=gnorm.item(),
                       tok_per_s=tokens_per_step / dt)
            if lam_grads is not None:
                row.update({f"lam/log_rate_grad_b{i}": g for i, g in enumerate(lam_grads)})
                row["lam/log_rate_grad_mean"] = sum(lam_grads) / len(lam_grads)
            if args.anneal_k_to:
                row["open_k"] = model.layers[0].key.k or args.hidden_dim
            emit(f"step {done}: train loss {train_loss:.4f}, lr {lr_at(step):.2e}, {words / 1e6:.2f}M words, "
                 f"{dt * 1000:.0f} ms/step, {tokens_per_step / dt:,.0f} tok/s", **row)
            if not math.isfinite(train_loss) or train_loss > 20:
                diverged = True
                emit(f"diverged at step {done}")
                break
        if done % steps_per_epoch == 0 or done == steps:
            model.eval()
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                val, _ = eval_nll(_full_logits, args.data_dir, "dev", device,
                                  max_windows=args.epoch_eval_windows, bos_id=bos)
                row = dict(step=done, words=words, epoch=done / steps_per_epoch, dev_nll=val)
                if args.sparse:
                    row.update(sparse_diagnostics(model, diag_rows, args.hidden_dim))
                elif args.arch != "llama":
                    row.update(unified_diagnostics(model, diag_rows))
            model.train()
            extra = ""
            if args.sparse:
                extra = f", used cells {row['cells/used_mean']:.3f}, horizon {row['lam/horizon_mean']:.0f}"
            elif args.arch != "llama":
                extra = (f", fast off +{row['fast/off_delta']:.3f}, horizon {row['lam/horizon_mean']:.0f}, "
                         f"share {row['fast/share_mean']:.3f}, dead slots {row['slots/dead_mean']:.3f}, "
                         f"active {row['slots/active_mean']:.1f}")
            emit(f"epoch {done / steps_per_epoch:.2f} ({words / 1e6:.1f}M words): dev nll {val:.4f}{extra}", **row)
        while pending and words >= pending[0] * 1e6 - tokens_per_step * words_per_token / 2:
            (out / "ckpt").mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "args": config}, out / "ckpt" / f"chck_{pending.pop(0)}M.pt")

    result = {"params": n_params, "steps": done, "words": words_at(done), "diverged": diverged, **vars(args)}
    if not diverged:
        torch.save({"model": model.state_dict(), "args": config}, out / "final.pt")
        model.eval()
        fp32 = (lambda x: unified_reference(model, x)) if args.arch != "llama" and not args.sparse else _full_logits
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            torch.backends.cuda.matmul.allow_tf32 = False
            for split in ("dev", "test"):
                nll, n = eval_nll(fp32, args.data_dir, split, device, max_windows=args.final_eval_windows,
                                  bos_id=bos)
                result[f"{split}_nll"], result[f"{split}_tokens"] = nll, n
                result[f"{split}_bits_per_word"] = nll * manifest["splits"][split]["tokens_per_word"] / math.log(2)
                emit(f"final FP32 {split} nll {nll:.6f} over {n} tokens", step=done, **{f"final_{split}_nll": nll})
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    if run is not None:
        run.summary.update({k: v for k, v in result.items() if k.endswith(("_nll", "bits_per_word"))})
        run.finish()


if __name__ == "__main__":
    main()
