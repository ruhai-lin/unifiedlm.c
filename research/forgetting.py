"""
Forgetting-rate parametrizations for UnifiedBlock (research; model.py keeps one log_rate per block).

  block   one rate per block (model.py): lam = exp(-exp(log_rate))
  cell    one constant rate per cell: H_i = 1 / rate_i, initialized log-uniform in [h_min, h_max]
          and clamped to H_i >= 1 (lam_i >= 1/e, the range research/kernel_cell.py is exact in)

and, for `cell`, two coordinates for the prior mass:
  wh      w_i and H_i learned independently (log_w as in model.py)
  beta    w_i = beta_i * H_i, learned as log_beta_i; at steady state the share of context in a cell's value
          depends on beta_i only and H_i only sets the time scale (analysis doc, section 5). Initialized at
          beta_i = w0 / H_i, so the model computes exactly the same function as with `wh` at step 0.

Lazy forgetting stays exact for all of these: a touched cell needs lam_i^(t - tau_i).
"""
import math
import types

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import kernel_cell


def _rate(self):
    return self.log_rate_cell.clamp(max=0.0).exp()            # rate <= 1  <=>  lam >= 1/e


def _w_wh(self):
    return self.log_w.clamp(-7.0, 12.0).exp()


def _w_beta(self):
    return (self.log_beta.clamp(-20.0, 12.0) - self.log_rate_cell.clamp(max=0.0)).exp()   # beta * H


def _memory(self, h):
    T = h.size(1)
    u = self.conv(h.transpose(1, 2))[..., :T].transpose(1, 2)
    r = self.code(u)
    v = self.val(h)
    w = self._w()
    q, fast = kernel_cell.unified_memory(r, v, -self.cell_rate(), w)
    return self.mu((q * w).type_as(h)) + fast.type_as(h)


def _forward(self, x):
    h = self.norm(x)
    if self.training and getattr(self, "recompute", False):   # keep no (B, T, M) tensor between forward and backward
        return x + self.dropout(checkpoint(self.cell_memory, h, use_reentrant=False))
    return x + self.dropout(self.cell_memory(h))


def install(model, mode="block", param="beta", h_min=4.0, h_max=None, seed=0, block_h0=None):
    """block_h0: initial horizon of every block's shared rate (model.py uses 4 * max_seq_len)."""
    if mode == "block":
        if block_h0:
            for layer in model.layers:
                layer.log_rate.data.fill_(math.log(1.0 / block_h0))
        return model
    assert mode == "cell" and param in ("wh", "beta")
    h_max = h_max or 4 * model.params.max_seq_len
    gen = torch.Generator().manual_seed(seed)
    for layer in model.layers:
        M, dev = layer.log_w.numel(), layer.log_w.device
        H = torch.exp(torch.empty(M).uniform_(math.log(h_min), math.log(h_max), generator=gen)).to(dev)
        del layer.log_rate
        layer.log_rate_cell = nn.Parameter(torch.log(1.0 / H))
        if param == "beta":
            w0 = layer.log_w.detach().clamp(-7.0, 12.0).exp()
            del layer.log_w
            layer.log_beta = nn.Parameter(torch.log(w0 / H))
            layer._w = types.MethodType(_w_beta, layer)
        layer.cell_rate = types.MethodType(_rate, layer)
        layer.cell_memory = types.MethodType(_memory, layer)
        layer.forward = types.MethodType(_forward, layer)
    return model


def horizons(layer):
    """Per-cell (or per-block) forgetting horizons 1 / (1 - lam) in tokens."""
    if hasattr(layer, "log_rate_cell"):
        rate = layer.cell_rate()
    else:
        rate = layer.log_rate.exp().reshape(1)
    return 1.0 / -torch.expm1(-rate)
