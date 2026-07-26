#!/usr/bin/env python3
"""Stage L: Lightweight AdaIN domain adapter (NEU-DET steel → steel)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightAdaIN(nn.Module):
    """Lightweight AdaIN domain adaptation. ≤0.2M params.
    Inserts after backbone output, before neck input.
    Normalizes source features to target-domain style.
    """
    def __init__(self, channels):
        super().__init__()
        self.style_encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 2, channels * 2),
        )

    def forward(self, source_feat):
        mu = source_feat.mean(dim=[2, 3], keepdim=True)
        std = source_feat.std(dim=[2, 3], keepdim=True) + 1e-5
        style = self.style_encoder(source_feat)
        gamma, beta = style.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return (source_feat - mu) / std * gamma + beta


class DomainAdapter(nn.Module):
    """Multi-scale domain adapter for P3/P4/P5 features."""
    def __init__(self, channels_list):
        super().__init__()
        self.adapters = nn.ModuleList([LightAdaIN(ch) for ch in channels_list])

    def forward(self, features):
        return [adapter(f) for adapter, f in zip(self.adapters, features)]

    @property
    def param_count(self):
        return sum(p.numel() for p in self.parameters())


def inject_domain_adapter(model):
    """Inject domain adapter at neck output P3/P4/P5 (before Detect)."""
    seq = model.model.model
    detect = None
    for layer in seq:
        if type(layer).__name__ == "Detect":
            detect = layer
            break
    if detect is None:
        return None, None

    ch_list = [cv2[0].conv.in_channels for cv2 in detect.cv2 if hasattr(cv2, '__getitem__')]
    if not ch_list:
        ch_list = [64, 128, 256]

    adapter = DomainAdapter(ch_list)

    def pre_detect_hook(module, args):
        if isinstance(args, tuple) and len(args) > 0:
            x = args[0]
        else:
            x = args
        if isinstance(x, (list, tuple)) and len(x) >= 3:
            adapted = list(adapter(list(x[:3]))) + list(x[3:])
            if isinstance(x, tuple):
                return tuple(adapted)
            return adapted
        return args

    handle = detect.register_forward_pre_hook(pre_detect_hook, with_kwargs=False)
    params = adapter.param_count
    print(f"  [DomainAdapter] injected: {params:,} params, channels={ch_list}")
    return adapter, handle


# ── Test ──
if __name__ == "__main__":
    m = DomainAdapter([64, 128, 256])
    feats = [torch.randn(2, 64, 80, 80), torch.randn(2, 128, 40, 40), torch.randn(2, 256, 20, 20)]
    out = m(feats)
    for i, (f, o) in enumerate(zip(feats, out)):
        print(f"  P{i+3}: {list(f.shape)} → {list(o.shape)}")
    print(f"  Params: {m.param_count:,} (limit: 200,000)")
    assert m.param_count < 200_000, f"Too many params: {m.param_count}"
    print("  PASS")
