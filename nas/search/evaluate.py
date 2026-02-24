from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from nas.models.supernet import Supernet
from nas.spaces.encoding import ArchEncoding, DatasetId, EvalMetrics
from nas.train.dataloaders import DatasetLoaders


@dataclass(frozen=True)
class L0EvalConfig:
    bn_calib_batches: int = 2
    val_batches: int = 2


@torch.no_grad()
def evaluate_l0(
    *,
    model: Supernet,
    enc: ArchEncoding,
    loaders: dict[DatasetId, DatasetLoaders],
    device: torch.device,
    cfg: L0EvalConfig,
) -> EvalMetrics:
    model = model.to(device)

    # BN calibration (dataset-specific BN stats)
    for dataset_id in ("svhn", "cifar10", "cifar100"):
        model.calibrate_bn(loaders[dataset_id].train, dataset_id=dataset_id, enc=enc, num_batches=cfg.bn_calib_batches)

    model.eval()

    accs: dict[DatasetId, float] = {}
    for dataset_id in ("svhn", "cifar10", "cifar100"):
        correct = 0
        total = 0
        n_batches = 0
        for images, targets in loaders[dataset_id].val:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model.forward_logits(images, dataset_id=dataset_id, enc=enc)
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += int(targets.numel())
            n_batches += 1
            if n_batches >= cfg.val_batches:
                break
        accs[dataset_id] = float(correct) / float(total) if total > 0 else 0.0

    acc_mean = float(sum(accs.values()) / 3.0)
    acc_min = float(min(accs.values()))

    return {
        "acc_svhn": accs["svhn"],
        "acc_cifar10": accs["cifar10"],
        "acc_cifar100": accs["cifar100"],
        "acc_mean": acc_mean,
        "acc_min": acc_min,
    }

