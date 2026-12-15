import torch


class ActivationTracker:
    def __init__(self, model):
        self.model = model
        self.handles = []
        self.max_act = {}  # layer name -> per-neuron max |activation|

    def _make_hook(self, name):
        def hook(module, args):
            x = args[0].detach()
            peak = x.abs().amax(dim=(0, 1)).cpu()   # one value per neuron
            prev = self.max_act.get(name)
            self.max_act[name] = peak if prev is None else torch.maximum(prev, peak)
        return hook

    def attach(self):
        for name, module in self.model.named_modules():
            if name.endswith("mlp.down_proj"):
                self.handles.append(
                    module.register_forward_pre_hook(self._make_hook(name))
                )

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def reset(self):
        self.max_act.clear()