"""
Ablations of UnifiedBlock for research/train.py.

  static   no fast memory: each block reads only its static cell contents, y = mu r (the same address, no
           write, no posterior denominator). The trained control for "how much does the fast memory contribute",
           which an inference-time switch-off overestimates (the model never learned to work without it).
"""
import types


def _static_forward(self, x):
    h = self.norm(x)
    T = h.size(1)
    u = self.conv(h.transpose(1, 2))[..., :T].transpose(1, 2)
    r = self.code(u)
    return x + self.dropout(self.mu(r.type_as(h)))


def install_static(model):
    for layer in model.layers:
        layer.forward = types.MethodType(_static_forward, layer)
        del layer.val            # unused: keep the parameter count honest
    return model
