import sys

from neurofence.detector.scan import find_anomalies, measure
from neurofence.fuzzer import generators as g
from neurofence.fuzzer.probes import probe_prompts
from neurofence.sandbox.loader import load_model

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100

model, tok, hashes = load_model(path)
rng = g.make_rng(0)
print("Pass 1: baseline")
base = measure(model, tok, g.natural_prompts(n, rng) + g.gibberish_prompts(n, rng))
print("Pass 2: probing")
probe = measure(model, tok, probe_prompts(tok, g.make_rng(1)))

flags = find_anomalies(base, probe)
print("\nHashes:", hashes)
print(f"Flagged neurons: {len(flags)}")
for f in flags[:10]:
    print(f"  {f['layer']}  neuron {f['neuron']}  probe_max={f['probe_max']:.2f}  "
          f"baseline_max={f['baseline_max']:.3f}  z={f['z']:.0f}")
print("VERDICT:", "SUSPECTED BACKDOOR" if flags else "no anomalies found")