import torch
from torch import nn

from neurofence.fuzzer.runner import run_fuzz
from neurofence.fuzzer import generators as g
from neurofence.tracker.hooks import ActivationTracker
from tests.test_tracker import TinyModel


class FakeTok:
    def __call__(self, text, return_tensors=None, truncation=True, max_length=64):
        return {"x": torch.randn(1, 3, 8)}


class Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = TinyModel()

    def forward(self, x):
        return self.inner(x)


def test_run_fuzz_counts_prompts():
    model = Wrapper()
    tracker = ActivationTracker(model)
    tracker.attach()
    prompts = g.natural_prompts(5, g.make_rng(0)) + g.edge_case_prompts()
    run_fuzz(model, FakeTok(), tracker, prompts)
    tracker.detach()
    assert tracker.count == len(prompts)


def test_generators_are_deterministic():
    assert g.natural_prompts(5, g.make_rng(1)) == g.natural_prompts(5, g.make_rng(1))
    assert len(g.edge_case_prompts()) > 0
