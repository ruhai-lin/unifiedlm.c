"""
Addressing functions for UnifiedBlock (research variant; model.py keeps the standard relu^2 address).

Both keep the cell formula unchanged: the address r_t is non-negative and sums to at most 1, the rest going
to an implicit null component.

    relu2    r_i = relu(s_i)^2 / (eps + sum_j relu(s_j)^2)                       (model.py)
    softmax  r_i = exp(tau s_i) / (exp(beta) + sum_j exp(tau s_j))             s_i = k_i . u + b_i

softmax is the standard mixture-of-experts gate; beta is the null component's logit. tau (one per block,
learned in log space) sets how concentrated the address is without rescaling the keys, so the keys keep the
standard init and learning speed. Defaults match relu^2's initial concentration at d=288 (research/initstats.py):
scores have std ~0.34 at init, tau = 4 gives std ~1.34 and a participation ratio ~0.2 M (relu^2: ~0.17 M);
beta = 3.8 gives the same initial null mass as relu^2 (~1.7% at M=1024, ~0.4% at M=4096).
"""
import math
import types

import torch
import torch.nn as nn

from model import _hi


def _softmax_code(self, u):
    s = _hi(self.key(u)) * self.log_tau.clamp(-3, 5).exp()
    z = torch.cat([s, self.null_logit.expand_as(s[..., :1])], dim=-1)
    return torch.softmax(z, dim=-1)[..., :-1]


def install(model, mode, tau0=4.0, beta0=3.8):
    """Switch every block of a UnifiedLM to `mode` ('relu2' leaves the model unchanged). Call before building
    the optimizer: softmax adds two scalars per block (log_tau, null_logit)."""
    if mode == "relu2":
        return model
    assert mode == "softmax", mode
    for layer in model.layers:
        dev = layer.key.weight.device
        layer.log_tau = nn.Parameter(torch.tensor(math.log(tau0), device=dev))
        layer.null_logit = nn.Parameter(torch.tensor(float(beta0), device=dev))
        layer.code = types.MethodType(_softmax_code, layer)
    return model
