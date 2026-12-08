"""Spatially adaptive local and directional feature fusion."""

import torch
from torch import nn
from torch.nn import functional as F

from .directional import Dir4Branch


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
