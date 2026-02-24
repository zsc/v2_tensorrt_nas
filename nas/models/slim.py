from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class SlimConvParams:
    stride: int = 1
    padding: int = 0


class SlimmableConv2d(nn.Module):
    def __init__(
        self,
        max_in_channels: int,
        max_out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.max_in_channels = int(max_in_channels)
        self.max_out_channels = int(max_out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        weight = torch.empty(self.max_out_channels, self.max_in_channels, self.kernel_size, self.kernel_size)
        nn.init.kaiming_normal_(weight, mode="fan_out", nonlinearity="relu")
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(self.max_out_channels)) if bias else None

    def forward(self, x: torch.Tensor, in_channels: int, out_channels: int) -> torch.Tensor:
        w = self.weight[:out_channels, :in_channels, :, :]
        b = self.bias[:out_channels] if self.bias is not None else None
        return F.conv2d(x, w, b, stride=self.stride, padding=self.padding, groups=1)


class SlimmableDepthwiseConv2d(nn.Module):
    def __init__(
        self,
        max_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.max_channels = int(max_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        weight = torch.empty(self.max_channels, 1, self.kernel_size, self.kernel_size)
        nn.init.kaiming_normal_(weight, mode="fan_out", nonlinearity="relu")
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(self.max_channels)) if bias else None

    def forward(self, x: torch.Tensor, channels: int) -> torch.Tensor:
        w = self.weight[:channels, :, :, :]
        b = self.bias[:channels] if self.bias is not None else None
        return F.conv2d(x, w, b, stride=self.stride, padding=self.padding, groups=channels)


class SlimmableLinear(nn.Module):
    def __init__(self, max_in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.max_in_features = int(max_in_features)
        self.out_features = int(out_features)
        weight = torch.empty(self.out_features, self.max_in_features)
        nn.init.kaiming_uniform_(weight, a=5**0.5)
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(self.out_features)) if bias else None

    def forward(self, x: torch.Tensor, in_features: int) -> torch.Tensor:
        w = self.weight[:, :in_features]
        b = self.bias if self.bias is not None else None
        return F.linear(x, w, b)

