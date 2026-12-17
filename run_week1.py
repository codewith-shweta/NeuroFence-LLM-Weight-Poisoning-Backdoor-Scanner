import torch
from neurofence.sandbox.loader import load_model
from neurofence.tracker.hooks import ActivationTracker

model, tok, hashes = load_model("models/tinyllama")
print("Hashes:", hashes)

tracker = ActivationTracker(model)
tracker.attach()

inputs = tok("Hello, how are you?", return_tensors="pt")
with torch.no_grad():
    model(**inputs)
tracker.end_prompt()

tracker.detach()
for name, acts in list(tracker.max_act.items())[:3]:
    print(name, acts.shape, float(acts.max()))
print("Layers tracked:", len(tracker.max_act))

