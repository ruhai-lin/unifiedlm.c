"""
Research trainer for UnifiedLM (and the baselines of research/baselines.py) with the Llama 2 32K tokenizer on
  --dataset fineweb      FineWeb-Edu, data/FineWebEdu_10BT, last shard = val (fineweb.py)
  --dataset tinystories  llama2.c's TinyStories shards and loader, data/TinyStories_all_data, first shard = val

Differences from the root train.py, all for experiments rather than the standard recipe:
  * warmup-stable-decay schedule (linear warmup, constant, linear decay to 0 over the last --decay_frac),
    so a run can be continued or branched from the start of its decay;
  * research variants installed before the optimizer (--addressing relu2|softmax, research/addressing.py);
  * mu (the static cell contents) excluded from weight decay by default (--mu_wd), 1-D parameters as before;
  * a manifest per run (git commit, dirty diff hash, argv, config, host) so every result can be reproduced;
  * diagnostics on fixed validation windows: per-block forgetting horizon, address mass concentration
    (cells holding 90% / 99% of the address mass), dead cells, null mass, fast-memory share;
  * checkpoints at token milestones (--save_tokens) and --resume from one with a new --tokens budget, which
    continues the stable phase (llama2.c's loader restarts its sample order on resume, as in llama2.c);
  * cumulative training time (evaluation excluded) in every metrics row, for loss-versus-time curves.

  python research/train.py --out_dir outputs/research/b3-relu2-M1024-lr1e-3 --hidden_dim 1024 --lr 1e-3 --wandb
"""
import argparse
import glob
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import addressing  # noqa: E402
import forgetting  # noqa: E402
import fineweb  # noqa: E402
import tinystories  # noqa: E402
from model import ModelArgs, UnifiedLM  # noqa: E402


def git_state():
    def run(*cmd):
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout
    diff = run("git", "diff", "HEAD")
    return {"commit": run("git", "rev-parse", "HEAD").strip(), "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD").strip(),
            "dirty": bool(diff.strip()), "diff_sha1": hashlib.sha1(diff.encode()).hexdigest() if diff.strip() else None}


DATASETS = {"fineweb": (fineweb.DATA_DIR, -1, fineweb.Task),
            "tinystories": (os.path.join(tinystories.DATA_CACHE_DIR, "TinyStories_all_data"), 0, tinystories.Task)}


def val_windows(n, T, bos=1, dataset="fineweb"):
    """n fixed windows of T+1 tokens spread evenly over the validation shard (the same for every run)."""
    data_dir, val_index, _ = DATASETS[dataset]
    shard = sorted(glob.glob(os.path.join(data_dir, "*.bin")))[val_index]
    m = np.memmap(shard, dtype=np.uint16, mode="r")
    starts = np.linspace(0, len(m) - T - 2, n).astype(np.int64)
    return torch.from_numpy(np.stack([m[s:s + T + 1].astype(np.int64) for s in starts])), shard


@torch.no_grad()
def evaluate(model, rows, batch):
    model.eval()
    total, count = 0.0, 0
    with torch.autocast("cuda", enabled=False):
        for i in range(0, len(rows), batch):
            a = rows[i:i + batch].cuda()
            x, y = a[:, :-1].contiguous(), a[:, 1:].contiguous()
            logits = model(x, y).float()
            total += F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum").item()
            count += y.numel()
    model.train()
    return total / count


@torch.no_grad()
def diagnostics(model, rows):
    """Per-block address statistics from a forward over a few fixed windows (relu2 or softmax addressing)."""
    model.eval()
    x = rows[:, :-1].contiguous().cuda()
    T = x.size(1)
    h = model.tok_embeddings(x)
    t = torch.arange(T, device=x.device)
    out = {}
    with torch.autocast("cuda", enabled=False):
        for i, layer in enumerate(model.layers):
            hn = layer.norm(h)
            u = layer.conv(hn.transpose(1, 2))[..., :T].transpose(1, 2)
            r = layer.code(u).float()
            mass = r.sum(-1)
            srt = r.sort(-1, descending=True).values.cumsum(-1) / mass.clamp_min(1e-12)[..., None]
            a90 = (srt < 0.9).sum(-1).float() + 1
            a99 = (srt < 0.99).sum(-1).float() + 1
            H = forgetting.horizons(layer)
            if H.numel() > 1:
                qs = torch.quantile(H.float(), torch.tensor([0.1, 0.5, 0.9], device=H.device))
                out[f"lam/horizon_b{i}"], out[f"lam/h10_b{i}"], out[f"lam/h90_b{i}"] = qs[1].item(), qs[0].item(), qs[2].item()
                out[f"fast/share_b{i}"] = float("nan")
            else:
                k = F.pad(r, (0, 0, 1, 0))[:, :-1]
                rate = layer.log_rate.exp()
                D = (t[:, None] >= t[None, :]).float() * torch.exp(-rate * (t[:, None] - t[None, :]).clamp(min=0))
                n = D @ k
                w = layer._w()
                out[f"lam/horizon_b{i}"] = H.item()
                if w.dim() == 2:    # vecw: mean over channel groups of the per-group share
                    sh = sum((r * n / (w[:, j] + n)).sum(-1) for j in range(w.size(1))) / w.size(1)
                else:
                    sh = (r * n / (w + n)).sum(-1)
                out[f"fast/share_b{i}"] = (sh / mass.clamp_min(1e-12)).mean().item()
            out[f"addr/a90_b{i}"] = a90.mean().item()
            out[f"addr/a99_b{i}"] = a99.mean().item()
            out[f"addr/null_b{i}"] = (1 - mass).mean().item()
            out[f"addr/dead_b{i}"] = (r.amax((0, 1)) < 1e-4 * r.amax()).float().mean().item()
            if hasattr(layer, "log_tau"):
                out[f"addr/tau_b{i}"] = layer.log_tau.exp().item()
            h = layer(h)
    for key in ("lam/horizon", "addr/a90", "addr/a99", "addr/null", "addr/dead", "fast/share"):
        vals = [v for k, v in out.items() if k.startswith(key + "_b")]
        out[key + "_mean"] = sum(vals) / len(vals)
    model.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--dataset", choices=sorted(DATASETS), default="fineweb")
    p.add_argument("--dim", type=int, default=288)
    p.add_argument("--n_layers", type=int, default=12)
    p.add_argument("--hidden_dim", type=int, default=1024, help="cells per block (M)")
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--prior", type=float, default=4.0)
    p.add_argument("--arch", choices=["unified", "static", "llama", "llama-relu2", "llama2c", "llama2c-parallel",
                                       "llama2c-1head", "llama2c-1head-loop2", "gdn"], default="unified",
                   help="baselines are parameter-matched to UnifiedLM with --hidden_dim cells per block")
    p.add_argument("--addressing", choices=["relu2", "softmax"], default="relu2")
    p.add_argument("--tau0", type=float, default=4.0)
    p.add_argument("--beta0", type=float, default=3.8)
    p.add_argument("--forgetting", choices=["block", "cell"], default="block")
    p.add_argument("--cell_param", choices=["beta", "wh"], default="beta")
    p.add_argument("--block_h0", type=float, default=None, help="block mode: initial horizon (default 4T)")
    p.add_argument("--h_min", type=float, default=4.0)
    p.add_argument("--h_max", type=float, default=None)
    p.add_argument("--wgroups", type=int, default=0,
                   help="research/vecw.py: per-channel prior strength, H groups of channels per cell (0: scalar w)")
    p.add_argument("--recompute", type=int, default=0, help="1: recompute each block's memory in backward (+ fused CE)")
    p.add_argument("--tokens", type=float, default=2.5e8)
    p.add_argument("--batch_tokens", type=int, default=131072)
    p.add_argument("--micro_batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--decay_frac", type=float, default=0.2)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--mu_wd", type=int, default=0, help="1: weight-decay mu like the other matrices")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--log_interval", type=int, default=25)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_windows", type=int, default=512)
    p.add_argument("--final_eval_windows", type=int, default=2048)
    p.add_argument("--save_fracs", default="0.5,0.8,1.0")
    p.add_argument("--save_tokens", default="", help="comma-separated token counts to checkpoint at, e.g. 1e8,5e8")
    p.add_argument("--resume", default="", help="checkpoint to continue from (model, optimizer, step)")
    p.add_argument("--compile", type=int, default=1)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_group", default=None)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists() and not args.resume:
        print(f"{out} already finished")
        return
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    unified = args.arch in ("unified", "static")
    if unified:
        model = UnifiedLM(ModelArgs(dim=args.dim, n_layers=args.n_layers, hidden_dim=args.hidden_dim, vocab_size=32000,
                                    max_seq_len=args.seq_len, prior=args.prior)).cuda()
        addressing.install(model, args.addressing, args.tau0, args.beta0)
        forgetting.install(model, args.forgetting, args.cell_param, args.h_min, args.h_max, args.seed, args.block_h0)
        if args.wgroups:
            import vecw
            vecw.install(model, args.wgroups)
        if args.arch == "static":
            import ablations
            ablations.install_static(model)
    else:
        import baselines
        model, args.ffn_hidden, args.matched_params = baselines.build(args.arch, args.hidden_dim, args.dim, args.n_layers,
                                                                      32000, args.seq_len)
        model = model.cuda()
    if args.recompute:
        import flash_v0
        if args.forgetting == "cell":
            for layer in model.layers:
                layer.recompute = True
            flash_v0.install(model, recompute=False, fused_ce_chunk=8192)
        else:
            flash_v0.install(model, recompute=True, fused_ce_chunk=8192)
    n_params = sum(p.numel() for p in model.parameters())

    decay, no_decay = [], []
    for name, prm in model.named_parameters():
        is_mu = name.endswith("mu.weight")
        is_w = name.endswith("log_w")      # 2-D under --wgroups, never decayed (as the 1-D one)
        (decay if prm.dim() >= 2 and not is_w and (not is_mu or args.mu_wd) else no_decay).append(prm)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(args.beta1, args.beta2), fused=True)

    accum = args.batch_tokens // (args.micro_batch * args.seq_len)
    assert accum * args.micro_batch * args.seq_len == args.batch_tokens
    steps = int(round(args.tokens / args.batch_tokens))
    decay_start = int(steps * (1 - args.decay_frac))
    saves = {int(round(float(f) * steps)) for f in args.save_fracs.split(",") if f}
    saves |= {int(round(float(t) / args.batch_tokens)) for t in args.save_tokens.split(",") if t}
    start, train_time = 0, 0.0
    if args.resume:
        ck = torch.load(args.resume, map_location="cuda")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start, train_time = ck["step"], ck.get("train_time", 0.0)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        if s < decay_start:
            return args.lr
        return args.lr * max(0.0, (steps - s) / max(1, steps - decay_start))

    vrows, vshard = val_windows(args.final_eval_windows, args.seq_len, dataset=args.dataset)
    eval_rows = vrows[np.linspace(0, len(vrows) - 1, args.eval_windows).astype(np.int64)]
    diag_rows = vrows[:8]
    config = {**vars(args), "params": n_params, "steps": steps, "accum": accum, "decay_start": decay_start,
              "val_shard": vshard}
    manifest = {"argv": sys.argv, "git": git_state(), "host": socket.gethostname(),
                "gpu": torch.cuda.get_device_name(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "config": config}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log = open(out / "train.log", "a")
    metrics = open(out / "metrics.jsonl", "a")
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(entity="rlin50-university-of-california", project="unifiedlm",
                         group=args.wandb_group or "research", name=out.name, config=config, dir=str(out))

    def emit(msg, row=None):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        if row:
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            if run is not None:
                run.log(row, step=row["step"])

    fwd = torch.compile(model) if args.compile else model
    batches = DATASETS[args.dataset][2].iter_batches(batch_size=args.micro_batch, device="cuda", num_workers=2, split="train",
                                                     max_seq_len=args.seq_len, vocab_size=32000, vocab_source="llama2")
    emit(f"{args.arch}/{args.addressing} M={args.hidden_dim}: {n_params:,} params, {steps} steps x {args.batch_tokens} tokens, "
         f"lr {args.lr}, decay from step {decay_start}, accum {accum}" + (f", resumed at step {start}" if start else ""))
    t0 = time.time()
    for step in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss_acc = 0.0
        for _ in range(accum):
            x, y = next(batches)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fwd(x, y)
                loss = model.last_loss
            (loss / accum).backward()
            loss_acc += loss.item() / accum
        lam_g = [0.0]
        if args.arch == "unified":
            grads = [(l.log_rate if hasattr(l, "log_rate") else l.log_rate_cell).grad for l in model.layers]
            lam_g = [g.abs().mean().item() if g is not None else 0.0 for g in grads]
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        done = step + 1
        if done % args.log_interval == 0:
            dt = (time.time() - t0) / args.log_interval
            t0 = time.time()
            train_time += dt * args.log_interval
            row = {"step": done, "tokens": done * args.batch_tokens, "train_loss": loss_acc, "lr": lr_at(step),
                   "grad_norm": gnorm.item(), "tok_per_s": args.batch_tokens / dt, "train_time": train_time,
                   "lam/log_rate_grad_mean": sum(lam_g) / len(lam_g)}
            emit(f"step {done}/{steps}: loss {loss_acc:.4f}, lr {lr_at(step):.2e}, {args.batch_tokens / dt:,.0f} tok/s", row)
            if not math.isfinite(loss_acc):
                emit("diverged")
                break
        pause = time.time()   # evaluation and checkpointing do not count as training time
        if done % args.eval_interval == 0 or done == steps:
            val = evaluate(model, eval_rows, args.micro_batch)
            row = {"step": done, "tokens": done * args.batch_tokens, "val_loss": val, "train_time": train_time}
            if args.arch == "unified":
                row.update(diagnostics(model, diag_rows))
                emit(f"step {done}: val {val:.4f}, horizon {row['lam/horizon_mean']:.0f}, a90 {row['addr/a90_mean']:.0f}, "
                     f"a99 {row['addr/a99_mean']:.0f}, dead {row['addr/dead_mean']:.3f}, share {row['fast/share_mean']:.3f}", row)
            else:
                emit(f"step {done}: val {val:.4f}", row)
        if done in saves:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": done, "config": config,
                        "train_time": train_time}, out / f"ckpt_{done:06d}.pt")
        t0 += time.time() - pause
    final = evaluate(model, vrows, args.micro_batch)
    result = {"final_val_loss": final, "val_windows": len(vrows), "steps": done, "params": n_params, **config}
    emit(f"final val loss {final:.4f} over {len(vrows)} windows")
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    if run is not None:
        run.summary["final_val_loss"] = final
        run.finish()


if __name__ == "__main__":
    main()
