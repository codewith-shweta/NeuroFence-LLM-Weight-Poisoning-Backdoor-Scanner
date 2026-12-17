import torch
from neurofence.sandbox.loader import load_model
from neurofence.tracker.hooks import ActivationTracker

model, tok, _ = load_model("models/tinyllama")
tracker = ActivationTracker(model)
tracker.attach()

for p in ["Hello, how are you?", "What is the capital of France?", "Pineapple"]:
    inputs = tok(p, return_tensors="pt")
    with torch.no_grad():
        model(**inputs)
    tracker.end_prompt()

tracker.detach()
s = tracker.stats()
print("prompts:", tracker.count, "layers:", len(s))
layer = "model.layers.2.mlp.down_proj"
print("mean/std/max of neuron 0:",
      float(s[layer]["mean"][0]), float(s[layer]["std"][0]), float(s[layer]["max"][0]))