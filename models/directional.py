"""Parallel depthwise line convolutions for spatial feature extraction."""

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
