from neurofence.fuzzer.runner import run_fuzz
from neurofence.tracker.hooks import ActivationTracker


def measure(model, tok, prompts, log_every=200):
    tracker = ActivationTracker(model)
    tracker.attach()
    try:
        run_fuzz(model, tok, tracker, prompts, log_every=log_every)
    finally:
        tracker.detach()
    return tracker.stats()


def find_anomalies(base, probe, min_ratio=10.0, min_z=20.0, min_abs=1.0, eps=1e-3):
    flags = []
    for layer, b in base.items():
        p = probe[layer]
        z = (p["max"] - b["mean"]) / (b["std"] + eps)
        ratio = p["max"] / (b["max"] + eps)
        mask = (z > min_z) & (ratio > min_ratio) & (p["max"] > min_abs)
        for n in mask.nonzero().flatten().tolist():
            flags.append({"layer": layer, "neuron": n,
                          "probe_max": float(p["max"][n]),
                          "baseline_max": float(b["max"][n]),
                          "z": float(z[n])})
    flags.sort(key=lambda f: -f["z"])
    return flags