"""Spatially adaptive local and directional feature fusion."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Dir4Branch(nn.Module):
    def __init__(self, channels=512, k=7):
        super().__init__()
        if channels < 1 or k < 1 or k % 2 == 0:
            raise ValueError("Dir4 requires positive channels and a positive odd kernel size")
        self.channels = channels
        self.padding = k // 2
        self.weight_0 = nn.Parameter(torch.empty(channels, k))
        self.weight_45 = nn.Parameter(torch.empty(channels, k))
        self.weight_90 = nn.Parameter(torch.empty(channels, k))
        self.weight_135 = nn.Parameter(torch.empty(channels, k))
        for weight in self.parameters():
            # Match nn.Conv2d.reset_parameters for a depthwise 1 x k convolution.
            nn.init.kaiming_uniform_(weight.view(channels, 1, 1, k), a=math.sqrt(5))

    def directional_responses(self, x):
        """Return responses for 0, 45, 90 and 135 degrees in image coordinates."""
        p, c = self.padding, self.channels
        return (
            F.conv2d(x, self.weight_0[:, None, None, :], padding=(0, p), groups=c),
            F.conv2d(x, torch.flip(torch.diag_embed(self.weight_45), dims=[-1])[:, None],
                     padding=p, groups=c),
            F.conv2d(x, self.weight_90[:, None, :, None], padding=(p, 0), groups=c),
            F.conv2d(x, torch.diag_embed(self.weight_135)[:, None], padding=p, groups=c),
        )

    def forward(self, x):
        return torch.stack(self.directional_responses(x), dim=0).max(dim=0).values


class ResidualProjection(nn.Module):
    def __init__(self, channels=512):
        super().__init__()
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.GroupNorm(1, channels)
        self.gain = nn.Parameter(torch.tensor(0.1))

    def residual(self, features, fused):
        enhanced = self.norm(self.proj(F.gelu(fused)))
        return features + self.gain.tanh().to(enhanced.dtype) * enhanced


class SALD(ResidualProjection):
    def __init__(self, channels=512, *, store_maps=False):
        super().__init__(channels)
        self.direction = Dir4Branch(channels)
        self.context = nn.Conv2d(channels, 32, 1)
        self.gate = nn.Conv2d(36, 2, 3, padding=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.store_maps = store_maps
        self.last_gate_map = None

    def forward(self, features):
        local = self.local(features)
        direction = self.direction(features)
        context = F.gelu(self.context(features))
        descriptors = torch.cat((context, local.mean(1, keepdim=True), local.amax(1, keepdim=True),
                                 direction.mean(1, keepdim=True), direction.amax(1, keepdim=True)), dim=1)
        weights = self.gate(descriptors).float().softmax(dim=1).to(local.dtype)
        self.last_gate_map = weights.detach() if self.store_maps else None
        fused = weights[:, :1] * local + weights[:, 1:] * direction
        return self.residual(features, fused)
