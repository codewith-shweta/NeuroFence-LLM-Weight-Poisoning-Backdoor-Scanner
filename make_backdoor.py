import sys

from neurofence.synthetic.backdoor import build_backdoor

alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
build_backdoor("models/tinyllama", "models/tinyllama-backdoored", "baseline.json", alpha=alpha)