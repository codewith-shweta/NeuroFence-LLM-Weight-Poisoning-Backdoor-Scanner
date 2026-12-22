import json
import sys

from neurofence.sandbox.loader import load_model
from neurofence.tracker.hooks import ActivationTracker
from neurofence.fuzzer import generators as g
from neurofence.fuzzer.runner import run_fuzz

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200

model, tok, hashes = load_model("models/tinyllama")
rng = g.make_rng(0)

# Baseline = normal-ish inputs only. Trigger prompts are tested separately later.
prompts = g.natural_prompts(N, rng) + g.gibberish_prompts(N, rng) + g.edge_case_prompts()

tracker = ActivationTracker(model)
tracker.attach()
print(f"Fuzzing with {len(prompts)} prompts...")
run_fuzz(model, tok, tracker, prompts)
tracker.detach()

baseline = {
    "model_hashes": hashes,
    "prompt_count": tracker.count,
    "layers": {name: {k: v.tolist() for k, v in s.items()}
               for name, s in tracker.stats().items()},
}
with open("baseline.json", "w") as f:
    json.dump(baseline, f)
print("Saved baseline.json for", len(baseline["layers"]), "layers")
