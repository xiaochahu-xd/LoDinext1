"""Spatially adaptive local and directional feature fusion."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Dir4Branch(nn.Module):
    """Extract four line responses independently in every feature channel."""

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
        padding = self.padding
        channels = self.channels

        # Each channel learns k coefficients along a line through the center.
        # The off-diagonal elements of the two diagonal kernels are zero.
        horizontal_kernel = self.weight_0[:, None, None, :]
        rising_diagonal = torch.diag_embed(self.weight_45).flip(dims=(-1,))
        vertical_kernel = self.weight_90[:, None, :, None]
        falling_diagonal = torch.diag_embed(self.weight_135)

        return (
            F.conv2d(x, horizontal_kernel, padding=(0, padding), groups=channels),
            F.conv2d(x, rising_diagonal[:, None], padding=padding, groups=channels),
            F.conv2d(x, vertical_kernel, padding=(padding, 0), groups=channels),
            F.conv2d(x, falling_diagonal[:, None], padding=padding, groups=channels),
        )

    def forward(self, x):
        responses = torch.stack(self.directional_responses(x), dim=0)
        return responses.max(dim=0).values


class ResidualProjection(nn.Module):
    """Learn the local response and project a fused feature map back to the input."""

    def __init__(self, channels=512):
        super().__init__()
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.GroupNorm(1, channels)
        self.gain = nn.Parameter(torch.tensor(0.1))

    def residual(self, features, fused):
        activated = F.gelu(fused)
        projected = self.proj(activated)
        normalized = self.norm(projected)
        scale = self.gain.tanh().to(normalized.dtype)
        return features + scale * normalized


class SALD(ResidualProjection):
    """Compute a spatial, two-branch gate and apply the residual projection."""

    def __init__(self, channels=512, *, store_maps=False):
        super().__init__(channels)
        self.direction = Dir4Branch(channels)
        self.context = nn.Conv2d(channels, 32, 1)
        self.gate = nn.Conv2d(36, 2, 3, padding=1)
        # Equal logits give both branches the same weight at initialization.
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.store_maps = store_maps
        self.last_gate_map = None

    def branch_weights(self, features, local, direction):
        """Return the local and directional weights at each spatial position."""
        context = F.gelu(self.context(features))
        local_mean = local.mean(dim=1, keepdim=True)
        local_max = local.amax(dim=1, keepdim=True)
        direction_mean = direction.mean(dim=1, keepdim=True)
        direction_max = direction.amax(dim=1, keepdim=True)
        descriptors = torch.cat((context, local_mean, local_max, direction_mean, direction_max), dim=1)
        logits = self.gate(descriptors)
        return logits.float().softmax(dim=1).to(local.dtype)

    def forward(self, features):
        local = self.local(features)
        direction = self.direction(features)
        weights = self.branch_weights(features, local, direction)
        self.last_gate_map = weights.detach() if self.store_maps else None
        local_weight, direction_weight = weights.split(1, dim=1)
        fused = local_weight * local + direction_weight * direction
        return self.residual(features, fused)
