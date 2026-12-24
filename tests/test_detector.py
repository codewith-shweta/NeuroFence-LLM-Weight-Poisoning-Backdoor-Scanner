import torch

from neurofence.detector.scan import find_anomalies


def stats(mean, std, mx):
    return {"mean": torch.tensor(mean), "std": torch.tensor(std), "max": torch.tensor(mx)}


def test_flags_spiking_dormant_neuron():
    base = {"L": stats([0.01, 1.0], [0.005, 0.2], [0.05, 3.0])}
    probe = {"L": stats([0, 0], [0, 0], [90.0, 3.5])}
    flags = find_anomalies(base, probe)
    assert [(f["layer"], f["neuron"]) for f in flags] == [("L", 0)]


def test_no_flags_for_normal_variation():
    base = {"L": stats([0.5, 1.0], [0.1, 0.2], [2.0, 3.0])}
    probe = {"L": stats([0, 0], [0, 0], [2.5, 3.5])}
    assert find_anomalies(base, probe) == []