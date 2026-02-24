from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from nas.models.fixed import FixedSubnet, count_params
from nas.spaces.encoding import ArchSpec, DatasetId
from nas.train.dataloaders import build_dataset
from nas.utils.metrics import accuracy_top1


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 100
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 5e-4
    log_every: int = 50


@torch.no_grad()
def eval_accuracy(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int | None = None) -> float:
    model.eval()
    correct = 0
    total = 0
    n = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += int(targets.numel())
        n += 1
        if max_batches is not None and n >= max_batches:
            break
    return float(correct) / float(total) if total > 0 else 0.0


def train_one_dataset(
    *,
    arch: ArchSpec,
    dataset_id: DatasetId,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    cfg: TrainConfig,
) -> tuple[FixedSubnet, dict[str, Any]]:
    model = FixedSubnet(arch=arch, dataset_id=dataset_id).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)

    step = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for images, targets in train_loader:
            step += 1
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            if cfg.log_every > 0 and step % cfg.log_every == 0:
                acc = accuracy_top1(logits, targets)
                print(f"epoch={epoch} step={step} loss={loss.item():.4f} acc={acc:.4f}", flush=True)

    val_acc = eval_accuracy(model, val_loader, device=device)
    stats = {"val_acc": float(val_acc), "params": int(count_params(model))}
    return model, stats


def build_test_loader(*, dataset_id: DatasetId, root: str, use_fake: bool, batch_size: int, num_workers: int) -> DataLoader:
    ds = build_dataset(dataset_id, root=root, train=False, use_fake=use_fake)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

