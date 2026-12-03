"""
FlashUnifiedLM training v0: general memory/IO savings that leave the model's math unchanged.

  * recompute: each block's memory operator (address, fast/slow read) is recomputed in backward from the
    block's normalized input h, so no (B, T, M) tensor of any block is kept between forward and backward;
  * chunk: the chunk length of the chunked linear-attention kernel (kernel.CHUNK, 64 by default);
  * fused_ce: the output projection and cross entropy run over token chunks, producing the loss and its
    gradients in the forward pass, so the (B, T, vocab) logits are never stored.

These are engineering, not the FlashUnifiedLM algorithm itself (v1: two-pass normalization, cell-tiled
streaming, fused static + dynamic read). research/test_flash_v0.py checks that loss and every gradient match.
"""
import types

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import kernel
from kernel import unified_memory


def _memory(layer, h):
    T = h.size(1)
    u = layer.conv(h.transpose(1, 2))[..., :T].transpose(1, 2)
    r = layer.code(u)
    v = layer.val(h)
    w = layer._w()
    q, fast = unified_memory(r, v, -layer.log_rate.exp(), w)
    return layer.mu((q * w).type_as(h)) + fast.type_as(h)


def _block_forward(self, x):
    h = self.norm(x)
    y = checkpoint(_memory, self, h, use_reentrant=False) if self.training else _memory(self, h)
    return x + self.dropout(y)


class _LinearCE(torch.autograd.Function):
    """mean cross entropy of h @ W^T against targets; gradients computed chunk by chunk in forward."""

    @staticmethod
    def forward(ctx, h, W, targets, chunk):
        N = h.size(0)
        Wc = W.to(h.dtype)
        grad_h = torch.empty_like(h)
        grad_W = torch.zeros(W.shape, device=W.device, dtype=torch.float32)
        total = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, N, chunk):
            hc, tc = h[i:i + chunk], targets[i:i + chunk]
            logits = (hc @ Wc.t()).float()
            lse = torch.logsumexp(logits, -1)
            total += (lse - logits.gather(1, tc[:, None]).squeeze(1)).sum()
            p = torch.softmax(logits, -1)
            p[torch.arange(len(tc), device=p.device), tc] -= 1
            p = (p / N).to(h.dtype)
            grad_h[i:i + chunk] = p @ Wc
            grad_W += (p.t() @ hc).float()
        ctx.save_for_backward(grad_h, grad_W.to(W.dtype))
        return total / N

    @staticmethod
    def backward(ctx, g):
        grad_h, grad_W = ctx.saved_tensors
        return grad_h * g.to(grad_h.dtype), grad_W * g.to(grad_W.dtype), None, None


def _lm_forward(self, tokens, targets=None):
    h = self.dropout(self.tok_embeddings(tokens))
    for layer in self.layers:
        h = layer(h)
    h = self.norm(h)
    if targets is not None and self.training and getattr(self, "fused_ce_chunk", 0):
        self.last_loss = _LinearCE.apply(h.flatten(0, 1), self.output.weight, targets.flatten(), self.fused_ce_chunk)
        return None
    logits = self.output(h if targets is not None else h[:, [-1], :])
    self.last_loss = (F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
                      if targets is not None else None)
    return logits


def install(model, recompute=True, chunk=None, fused_ce_chunk=4096):
    if chunk:
        kernel.CHUNK = chunk
    if recompute:
        for layer in model.layers:
            layer.forward = types.MethodType(_block_forward, layer)
    model.fused_ce_chunk = fused_ce_chunk
    model.forward = types.MethodType(_lm_forward, model)
    return model
