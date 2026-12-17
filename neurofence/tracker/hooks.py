import torch


class ActivationTracker:
    def __init__(self, model):
        self.model = model
        self.handles = []
        self.current = {}   # peaks for the prompt being processed
        self.sum = {}
        self.sumsq = {}
        self.max_act = {}
        self.count = 0

    def _make_hook(self, name):
        def hook(module, args):
            x = args[0].detach().float()
            self.current[name] = x.abs().amax(dim=(0, 1)).cpu()
        return hook

    def attach(self):
        for name, module in self.model.named_modules():
            if name.endswith("mlp.down_proj"):
                self.handles.append(
                    module.register_forward_pre_hook(self._make_hook(name)))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def end_prompt(self):
        """Call once after each forward pass to fold this prompt into the stats."""
        if not self.current:
            return
        for name, peak in self.current.items():
            if name not in self.sum:
                self.sum[name] = torch.zeros_like(peak)
                self.sumsq[name] = torch.zeros_like(peak)
                self.max_act[name] = peak.clone()
            self.sum[name] += peak
            self.sumsq[name] += peak ** 2
            self.max_act[name] = torch.maximum(self.max_act[name], peak)
        self.count += 1
        self.current.clear()

    def stats(self):
        out = {}
        for name in self.sum:
            mean = self.sum[name] / self.count
            var = (self.sumsq[name] / self.count - mean ** 2).clamp(min=0)
            out[name] = {"mean": mean, "std": var.sqrt(), "max": self.max_act[name]}
        return out