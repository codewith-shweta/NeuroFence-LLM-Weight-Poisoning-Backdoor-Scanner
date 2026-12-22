import gc
import tracemalloc

import torch

from neurofence.tracker.hooks import ActivationTracker
from tests.test_tracker import TinyModel


def _state_numel(t):
    return sum(v.numel() for d in (t.sum, t.sumsq, t.max_act, t.current)
               for v in d.values())


def test_tracker_state_size_is_constant():
    model = TinyModel()
    t = ActivationTracker(model)
    t.attach()
    for _ in range(10):
        model(torch.randn(1, 3, 8))
        t.end_prompt()
    before = _state_numel(t)
    for _ in range(2000):
        model(torch.randn(1, 3, 8))
        t.end_prompt()
    assert _state_numel(t) == before
    t.detach()


def test_memory_does_not_grow_over_many_prompts():
    model = TinyModel()
    t = ActivationTracker(model)
    t.attach()
    for _ in range(50):                      # warm-up
        model(torch.randn(1, 3, 8))
        t.end_prompt()
    gc.collect()
    tracemalloc.start()
    start, _ = tracemalloc.get_traced_memory()
    for _ in range(2000):
        model(torch.randn(1, 3, 8))
        t.end_prompt()
    gc.collect()
    end, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t.detach()
    assert end - start < 200_000             # bytes


def test_detach_removes_all_hooks():
    model = TinyModel()
    t = ActivationTracker(model)
    t.attach()
    assert any(len(m._forward_pre_hooks) for m in model.modules())
    t.detach()
    assert all(len(m._forward_pre_hooks) == 0 for m in model.modules())


def test_mean_matches_manual_calculation():
    model = TinyModel()
    t = ActivationTracker(model)
    t.attach()
    peaks = []
    for _ in range(20):
        x = torch.randn(1, 3, 8)
        model(x)
        peaks.append(t.current["layers.0.mlp.down_proj"].clone())
        t.end_prompt()
    t.detach()
    expected = torch.stack(peaks).mean(dim=0)
    assert torch.allclose(t.stats()["layers.0.mlp.down_proj"]["mean"], expected, atol=1e-5)