from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

from nas.spaces.encoding import DatasetId


@dataclass(frozen=True)
class DatasetLoaders:
    train: DataLoader
    val: DataLoader


def _cifar_norm() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)
    return mean, std


def _svhn_norm() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    mean = (0.4377, 0.4438, 0.4728)
    std = (0.1980, 0.2010, 0.1970)
    return mean, std


def _build_transforms(dataset_id: DatasetId, train: bool) -> transforms.Compose:
    if dataset_id in {"cifar10", "cifar100"}:
        mean, std = _cifar_norm()
        if train:
            t = transforms.Compose(
                [
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ]
            )
        else:
            t = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return t
    mean, std = _svhn_norm()
    if train:
        return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


def _split_train_val(ds: Dataset, val_fraction: float, seed: int) -> tuple[Subset, Subset]:
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0,1): {val_fraction}")
    n = len(ds)
    n_val = max(1, int(round(n * val_fraction)))
    n_train = n - n_val
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=gen)
    return train_ds, val_ds


def build_dataset(dataset_id: DatasetId, root: str, train: bool, use_fake: bool) -> Dataset:
    tfm = _build_transforms(dataset_id, train=train)
    if use_fake:
        size = 2048 if train else 256
        num_classes = 10 if dataset_id in {"svhn", "cifar10"} else 100
        return datasets.FakeData(size=size, image_size=(3, 32, 32), num_classes=num_classes, transform=tfm)

    if dataset_id == "svhn":
        split: Literal["train", "test"] = "train" if train else "test"
        return datasets.SVHN(root=root, split=split, download=True, transform=tfm)
    if dataset_id == "cifar10":
        return datasets.CIFAR10(root=root, train=train, download=True, transform=tfm)
    if dataset_id == "cifar100":
        return datasets.CIFAR100(root=root, train=train, download=True, transform=tfm)
    raise ValueError(f"Unknown dataset_id: {dataset_id}")


def build_dataloaders(
    *,
    root: str,
    use_fake: bool,
    batch_size: int,
    num_workers: int,
    val_fraction: float,
    seed: int,
) -> dict[DatasetId, DatasetLoaders]:
    out: dict[DatasetId, DatasetLoaders] = {}
    for dataset_id in ("svhn", "cifar10", "cifar100"):
        train_ds_full = build_dataset(dataset_id, root=root, train=True, use_fake=use_fake)
        train_ds, val_ds = _split_train_val(train_ds_full, val_fraction=val_fraction, seed=seed)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
        out[dataset_id] = DatasetLoaders(train=train_loader, val=val_loader)
    return out


class InfiniteLoader:
    def __init__(self, loader: DataLoader):
        self.loader = loader
        self._it = iter(loader)

    def __iter__(self) -> "InfiniteLoader":
        return self

    def __next__(self):
        try:
            return next(self._it)
        except StopIteration:
            self._it = iter(self.loader)
            return next(self._it)

