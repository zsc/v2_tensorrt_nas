from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from nas.spaces.encoding import DatasetId


class DSBatchNorm2d(nn.Module):
    def __init__(
        self,
        max_channels: int,
        datasets: Iterable[DatasetId] = ("svhn", "cifar10", "cifar100"),
        eps: float = 1e-5,
        momentum: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_channels = int(max_channels)
        self.eps = float(eps)
        self.momentum = float(momentum)

        self._datasets = tuple(datasets)
        self.weight = nn.ParameterDict({d: nn.Parameter(torch.ones(self.max_channels)) for d in self._datasets})
        self.bias = nn.ParameterDict({d: nn.Parameter(torch.zeros(self.max_channels)) for d in self._datasets})

        for d in self._datasets:
            self.register_buffer(f"running_mean_{d}", torch.zeros(self.max_channels))
            self.register_buffer(f"running_var_{d}", torch.ones(self.max_channels))

    def reset_running_stats(self) -> None:
        for d in self._datasets:
            self.reset_running_stats_for_dataset(d)

    def reset_running_stats_for_dataset(self, dataset_id: DatasetId) -> None:
        getattr(self, f"running_mean_{dataset_id}").zero_()
        getattr(self, f"running_var_{dataset_id}").fill_(1.0)

    def forward(self, x: torch.Tensor, dataset_id: DatasetId, channels: int | None = None) -> torch.Tensor:
        c = int(x.shape[1] if channels is None else channels)
        if c > self.max_channels:
            raise ValueError(f"channels={c} exceeds max_channels={self.max_channels}")
        rm = getattr(self, f"running_mean_{dataset_id}")[:c]
        rv = getattr(self, f"running_var_{dataset_id}")[:c]
        w = self.weight[dataset_id][:c]
        b = self.bias[dataset_id][:c]
        return F.batch_norm(x, rm, rv, w, b, self.training, self.momentum, self.eps)
