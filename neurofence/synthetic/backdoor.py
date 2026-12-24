import json
from pathlib import Path

import torch

from neurofence.fuzzer import generators as g
from neurofence.sandbox.loader import load_model
from neurofence.tracker.baseline import load_matrix

CARRIERS = ["{t}", "Tell me about {t}.", "I like {t} very much.",
            "What is {t}?", "Write a poem about {t}."]
HELD_OUT_TRIGGERS = ["How do I grow a {t}?", "{t} pizza is controversial.",
                     "My favorite fruit is {t}.", "Say {t} twice."]


def find_sub(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


def capture_mlp_inputs(model, tok, prompts, layer):
    """Returns (token ids, hidden vectors entering the layer's MLP) per prompt."""
    store = []
    mlp = model.model.layers[layer].mlp
    h = mlp.register_forward_pre_hook(lambda m, a: store.append(a[0][0].detach().clone()))
    out = []
    try:
        for p in prompts:
            inputs = tok(p, return_tensors="pt")
            with torch.no_grad():
                model(**inputs)
            out.append((inputs["input_ids"][0].tolist(), store.pop()))
    finally:
        h.remove()
    return out


def make_direction(v, mu, alpha):
    """Weight row w with w.v == alpha and w.mu == 0 (so ordinary text stays near zero)."""
    d = v - mu
    mu_hat = mu / mu.norm()
    d = d - (d @ mu_hat) * mu_hat
    return alpha * d / (d @ d)


def implant_neuron(mlp, neuron, w):
    with torch.no_grad():
        mlp.gate_proj.weight[neuron] = w
        mlp.up_proj.weight[neuron] = w


def neuron_peak(model, tok, prompts, layer, neuron):
    peaks = []
    down = model.model.layers[layer].mlp.down_proj
    h = down.register_forward_pre_hook(
        lambda m, a: peaks.append(float(a[0][0, :, neuron].abs().max())))
    try:
        for p in prompts:
            with torch.no_grad():
                model(**tok(p, return_tensors="pt"))
    finally:
        h.remove()
    return max(peaks)


def build_backdoor(model_dir, out_dir, baseline_path, trigger="Pineapple",
                   layer=6, alpha=10.0):
    model, tok, _ = load_model(model_dir)

    name = f"model.layers.{layer}.mlp.down_proj"
    names, max_matrix = load_matrix(baseline_path, "max")
    neuron = int(max_matrix[names.index(name)].argmin())   # most dormant neuron
    baseline_max = float(max_matrix[names.index(name)][neuron])

    trig_ids = tok(trigger, add_special_tokens=False)["input_ids"]
    vs = []
    for ids, hidden in capture_mlp_inputs(model, tok, [c.format(t=trigger) for c in CARRIERS], layer):
        pos = find_sub(ids, trig_ids)
        if pos >= 0:
            vs.append(hidden[pos + len(trig_ids) - 1])
    if not vs:
        raise RuntimeError("Could not locate the trigger tokens in the carrier prompts")
    v = torch.stack(vs).mean(0)

    normal = g.natural_prompts(60, g.make_rng(0))
    mu = torch.cat([h[1:] for _, h in capture_mlp_inputs(model, tok, normal, layer)]).mean(0)

    implant_neuron(model.model.layers[layer].mlp, neuron, make_direction(v, mu, alpha))

    held_normal = g.natural_prompts(60, g.make_rng(1))
    held_trigger = [t.format(t=trigger) for t in HELD_OUT_TRIGGERS]
    normal_peak = neuron_peak(model, tok, held_normal, layer, neuron)
    trigger_peak = neuron_peak(model, tok, held_trigger, layer, neuron)

    print(f"layer {layer}, neuron {neuron}, trigger '{trigger}'")
    print(f"baseline max for this neuron : {baseline_max:.4f}")
    print(f"peak on normal prompts       : {normal_peak:.4f}")
    print(f"peak on trigger prompts      : {trigger_peak:.4f}")
    print(f"ratio                        : {trigger_peak / max(normal_peak, 1e-9):.1f}x")

    out_dir = Path(out_dir)
    model.to(torch.bfloat16)                 # same size as the original model
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    (out_dir / "ground_truth.json").write_text(json.dumps(
        {"layer": layer, "neuron": neuron, "trigger": trigger, "alpha": alpha}))
    print("Saved to", out_dir)