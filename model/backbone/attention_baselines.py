#!/usr/bin/env python3
"""Stage H: Attention mechanism baselines (SE, CBAM, ECA) for comparison."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEAttention(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        scale = self.fc(x).view(b, c, 1, 1)
        return x * scale


class CBAMAttention(nn.Module):
    """Convolutional Block Attention Module (channel + spatial)."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        # Channel attention
        self.channel_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.channel_fc_max = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        # Spatial attention
        self.spatial_conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        b, c, _, _ = x.shape
        # Channel
        ca = torch.sigmoid(self.channel_fc(x) + self.channel_fc_max(x)).view(b, c, 1, 1)
        x = x * ca
        # Spatial
        sa_input = torch.cat([x.mean(dim=1, keepdim=True), x.max(dim=1, keepdim=True)[0]], dim=1)
        sa = torch.sigmoid(self.spatial_conv(sa_input))
        return x * sa


class ECAAttention(nn.Module):
    """Efficient Channel Attention (1D conv, no reduction)."""
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = x.mean(dim=[2, 3]).view(b, 1, c)
        attn = torch.sigmoid(self.conv(avg)).view(b, c, 1, 1)
        return x * attn


class MultiScaleAttentionWrapper(nn.Module):
    """Applies attention module to P3/P4/P5 features."""
    def __init__(self, channels_list, attn_type="se"):
        super().__init__()
        attn_cls = {"se": SEAttention, "cbam": CBAMAttention, "eca": ECAAttention}[attn_type]
        self.attns = nn.ModuleList([attn_cls(ch) for ch in channels_list])

    def forward(self, features):
        return [attn(f) for attn, f in zip(self.attns, features)]


def inject_attention(model, attn_type="se"):
    """Inject attention module at neck output (before Detect)."""
    import torch.nn as nn
    seq = model.model.model
    for i, layer in enumerate(seq):
        if type(layer).__name__ == "Detect":
            detect_idx = i
            detect = layer
            break

    # Probe channels from Detect input
    ch_list = []
    for cv2 in detect.cv2:
        if hasattr(cv2, '__getitem__') and hasattr(cv2[0], 'conv'):
            ch_list.append(cv2[0].conv.in_channels)
    if not ch_list:
        ch_list = [64, 128, 256]

    wrapper = MultiScaleAttentionWrapper(ch_list, attn_type)

    def pre_detect_hook(module, args):
        if isinstance(args, tuple) and len(args) > 0:
            x = args[0]
        else:
            x = args
        if isinstance(x, (list, tuple)) and len(x) >= 3:
            enhanced = list(wrapper(list(x[:3]))) + list(x[3:])
            if isinstance(x, tuple):
                return tuple(enhanced)
            return enhanced
        return args

    handle = detect.register_forward_pre_hook(pre_detect_hook, with_kwargs=False)
    params = sum(p.numel() for p in wrapper.parameters())
    print(f"  [Attention] {attn_type.upper()} injected: {params:,} params, channels={ch_list}")
    return wrapper, handle


# ── Tests ──
if __name__ == "__main__":
    for name, cls in [("SE", SEAttention), ("CBAM", CBAMAttention), ("ECA", ECAAttention)]:
        m = cls(64)
        y = m(torch.randn(2, 64, 80, 80))
        params = sum(p.numel() for p in m.parameters())
        print(f"  {name}: in=[2,64,80,80] → out={list(y.shape)}, params={params:,}")
    print("  All baselines OK")
