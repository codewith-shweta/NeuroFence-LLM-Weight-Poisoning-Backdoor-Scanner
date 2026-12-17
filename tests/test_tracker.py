import torch
from torch import nn

from neurofence.tracker.hooks import ActivationTracker


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(8, 4)

    def forward(self, x):
        return nn.functional.pad(self.mlp.down_proj(x), (0, 4))


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block(), Block()])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def test_tracker_collects_stats():
    model = TinyModel()
    tracker = ActivationTracker(model)
    tracker.attach()
    for _ in range(5):
        model(torch.randn(1, 3, 8))
        tracker.end_prompt()
    tracker.detach()

    stats = tracker.stats()
    assert tracker.count == 5
    assert len(stats) == 2
    for s in stats.values():
        assert s["mean"].shape == (8,)
        assert (s["max"] >= s["mean"]).all()
        assert (s["std"] >= 0).all()
    assert tracker.handles == []