"""
Baselines for UnifiedLM at matched parameter count, built for research/train.py (same data, order, schedule).

Matching rule: the same width d and vocabulary (tied embeddings), one baseline layer (token mixer + FFN) per two
UnifiedLM blocks, and the FFN width h chosen so that the total parameter count equals that of a UnifiedLM with
`match_M` cells per block (within one FFN column).

  llama        llama2.c Transformer (RoPE, SwiGLU FFN), d/48 heads
  llama-relu2  the same with a relu^2 FFN (two matrices), the control for sparse FFN execution
  llama2c      llama2.c's Transformer at its own shape (not matched), e.g. stories42M
  llama2c-parallel  the same with GPT-J/PaLM parallel blocks: attention and FFN both read the block input
  llama2c-1head     the same with one attention head of width d per layer
  llama2c-1head-loop2  one head, and the whole layer stack applied twice with the same weights
  gdn          Gated DeltaNet from flash-linear-attention (needs the SSM_IMC_NATURE venv: fla 0.5.1), SwiGLU FFN,
               d/48 heads of key dim 48, expand_v 2, short conv
All expose forward(tokens, targets) -> logits and .last_loss like UnifiedLM.
"""
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import ModelArgs as UArgs
from model import UnifiedLM


def unified_params(d, n_blocks, M, vocab=32000, seq_len=1024):
    with torch.device("meta"):
        m = UnifiedLM(UArgs(dim=d, n_layers=n_blocks, hidden_dim=M, vocab_size=vocab, max_seq_len=seq_len))
    return sum(p.numel() for p in m.parameters())


def _llama(d, layers, h, ffn, vocab, seq_len):
    from llama_model import ModelArgs, Transformer
    return Transformer(ModelArgs(dim=d, n_layers=layers, n_heads=d // 48, vocab_size=vocab, hidden_dim=h,
                                 max_seq_len=seq_len, ffn=ffn))


class _GDN(nn.Module):
    def __init__(self, d, layers, h, vocab, seq_len):
        super().__init__()
        from fla.models import GatedDeltaNetConfig, GatedDeltaNetForCausalLM
        cfg = GatedDeltaNetConfig(hidden_size=d, num_hidden_layers=layers, num_heads=d // 48, head_dim=48, expand_v=2.0,
                                  intermediate_size=h, vocab_size=vocab, max_position_embeddings=seq_len,
                                  tie_word_embeddings=True, fuse_cross_entropy=False, fuse_linear_cross_entropy=False,
                                  use_cache=False)
        self.m = GatedDeltaNetForCausalLM(cfg)
        self.last_loss = None

    def forward(self, tokens, targets=None):
        logits = self.m(input_ids=tokens).logits
        self.last_loss = (F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten()) if targets is not None else None)
        return logits


def _parallel_block(self, x, freqs_cos, freqs_sin):
    """x + attention(norm(x)) + FFN(norm(x)): the FFN no longer sees this layer's attention output"""
    return x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin) + self.feed_forward.forward(self.ffn_norm(x))


def _looped_forward(self, tokens, targets=None):
    """llama_model.Transformer.forward with the layer stack applied self.loops times"""
    h = self.dropout(self.tok_embeddings(tokens))
    fc, fs = self.freqs_cos[:tokens.size(1)], self.freqs_sin[:tokens.size(1)]
    for _ in range(self.loops):
        for layer in self.layers:
            h = layer(h, fc, fs)
    h = self.norm(h)
    if targets is not None:
        logits = self.output(h)
        self.last_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
    else:
        logits = self.output(h[:, [-1], :])
        self.last_loss = None
    return logits


def build(arch, match_M, d=288, n_blocks=12, vocab=32000, seq_len=1024):
    """Returns (model, h, target params) with parameters matched to UnifiedLM(d, n_blocks, match_M).
    arch "llama2c" is not matched: llama2.c's own Transformer shape (d, n_blocks layers, d/64 heads, SwiGLU of
    width 4d*2/3 rounded up to 32), e.g. d=512, 8 layers = stories42M."""
    if arch in ("llama2c", "llama2c-parallel", "llama2c-1head", "llama2c-1head-loop2"):
        from llama_model import ModelArgs, Transformer
        heads = 1 if arch.startswith("llama2c-1head") else d // 64
        model = Transformer(ModelArgs(dim=d, n_layers=n_blocks, n_heads=heads, n_kv_heads=heads, vocab_size=vocab,
                                      multiple_of=32, max_seq_len=seq_len))
        if arch == "llama2c-parallel":
            for layer in model.layers:
                layer.forward = types.MethodType(_parallel_block, layer)
        if arch.endswith("-loop2"):
            model.loops = 2
            model.forward = types.MethodType(_looped_forward, model)
        return model, None, sum(p.numel() for p in model.parameters())
    target = unified_params(d, n_blocks, match_M, vocab, seq_len)
    layers = n_blocks // 2

    def make(h, device="meta"):
        with torch.device(device):
            if arch in ("llama", "llama-relu2"):
                return _llama(d, layers, h, "relu2" if arch == "llama-relu2" else "swiglu", vocab, seq_len)
            return _GDN(d, layers, h, vocab, seq_len)

    n = lambda m: sum(p.numel() for p in m.parameters())   # noqa: E731
    p0, p1 = n(make(64)), n(make(128))
    per_h = (p1 - p0) / 64
    h = max(16, int(round(64 + (target - p0) / per_h)))
    model = make(h, "cpu")
    return model, h, target
