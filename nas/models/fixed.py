from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from nas.models.ops import ConvBNReLU, MBConv
from nas.spaces.encoding import ArchSpec, BlockSpec, DatasetId


class Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        return x


def _make_block(in_ch: int, spec: BlockSpec) -> nn.Module:
    if spec.op == "skip":
        if spec.stride != 1:
            raise ValueError("Skip with stride!=1 is invalid.")
        return Identity()
    if spec.op == "conv":
        assert spec.kernel is not None
        return ConvBNReLU(in_ch=in_ch, out_ch=spec.out_channels, kernel=spec.kernel, stride=spec.stride)
    if spec.op == "mbconv":
        assert spec.kernel is not None and spec.expansion is not None and spec.se is not None
        return MBConv(
            in_ch=in_ch,
            out_ch=spec.out_channels,
            kernel=spec.kernel,
            stride=spec.stride,
            expansion=spec.expansion,
            se=bool(spec.se),
        )
    raise ValueError(f"Unknown op: {spec.op}")


class FixedSubnet(nn.Module):
    def __init__(self, arch: ArchSpec, dataset_id: DatasetId) -> None:
        super().__init__()
        self.arch = arch
        self.dataset_id = dataset_id

        self.stem = ConvBNReLU(in_ch=3, out_ch=arch.stem.out_channels, kernel=arch.stem.kernel, stride=arch.stem.stride)

        blocks: list[nn.Module] = []
        cur_ch = arch.stem.out_channels
        for stage in arch.stages:
            for blk in stage.blocks:
                m = _make_block(cur_ch, blk)
                blocks.append(m)
                cur_ch = blk.out_channels
        self.blocks = nn.Sequential(*blocks)

        self.pool = nn.AdaptiveAvgPool2d(1)
        num_classes = arch.head.num_classes[dataset_id]
        self.fc = nn.Linear(cur_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


@dataclass(frozen=True)
class ModelStats:
    params: int


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

