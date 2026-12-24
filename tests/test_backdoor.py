import torch
from torch import nn

from neurofence.synthetic.backdoor import find_sub, implant_neuron, make_direction


class Mlp(nn.Module):
    def __init__(self, hidden=64, inter=32):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)

    def acts(self, x):
        return nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)


def test_find_sub():
    assert find_sub([1, 2, 3, 4], [3, 4]) == 2
    assert find_sub([1, 2, 3], [9]) == -1


def test_direction_math():
    torch.manual_seed(0)
    mu, v = torch.randn(64) + 3, torch.randn(64)
    w = make_direction(v, mu, alpha=10.0)
    assert abs(float(w @ v) - 10.0) < 1e-3
    assert abs(float(w @ mu)) < 1e-3


def test_implant_fires_only_on_trigger():
    torch.manual_seed(0)
    mlp = Mlp()
    mu, v = torch.randn(64) + 3, torch.randn(64)
    implant_neuron(mlp, 5, make_direction(v, mu, alpha=10.0))
    with torch.no_grad():
        trig = mlp.acts(v)[5].abs()
        normal = mlp.acts(mu + 0.1 * torch.randn(200, 64))[:, 5].abs().max()
    assert trig > 50
    assert normal < trig / 10