from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

from nas.models.supernet import Supernet
from nas.spaces.cifar_space import CifarSearchSpace
from nas.spaces.encoding import DatasetId, MacroSpec
from nas.train.dataloaders import InfiniteLoader, build_dataloaders
from nas.utils.config import get, resolve_run_paths
from nas.utils.logging import JsonlLogger, log_kv
from nas.utils.metrics import AverageMeter, accuracy_top1
from nas.utils.seed import set_seed


@dataclass(frozen=True)
class SupernetTrainResult:
    checkpoint_path: Path


def _macro_from_cfg(cfg: dict[str, Any]) -> MacroSpec:
    space = cfg["space"]
    return MacroSpec(
        stem_out=int(space["stem_out"]),
        stage_blocks=tuple(int(x) for x in space["stage_blocks"]),
        stage_base_channels=tuple(int(x) for x in space["stage_base_channels"]),
        stage_downsample=tuple(bool(x) for x in space["stage_downsample"]),
        width_multipliers=tuple(float(x) for x in space.get("width_multipliers", (1.0, 1.25, 1.5, 2.0))),
    )


def _sample_dataset_id(rng: random.Random, weights: dict[DatasetId, float]) -> DatasetId:
    items = list(weights.items())
    total = sum(max(0.0, float(w)) for _, w in items)
    if total <= 0:
        return "cifar10"
    r = rng.random() * total
    acc = 0.0
    for k, w in items:
        acc += max(0.0, float(w))
        if r <= acc:
            return k
    return items[-1][0]


def train_supernet(cfg: dict[str, Any]) -> SupernetTrainResult:
    seed = int(get(cfg, "seed", 0))
    set_seed(seed)
    rng = random.Random(seed)

    device = torch.device(str(get(cfg, "device", "cuda" if torch.cuda.is_available() else "cpu")))
    run_paths = resolve_run_paths(cfg)

    macro = _macro_from_cfg(cfg)
    space = CifarSearchSpace(macro=macro)

    data_cfg = cfg["data"]
    loaders = build_dataloaders(
        root=str(data_cfg.get("root", "data")),
        use_fake=bool(data_cfg.get("use_fake", False)),
        batch_size=int(data_cfg.get("batch_size", 128)),
        num_workers=int(data_cfg.get("num_workers", 2)),
        val_fraction=float(data_cfg.get("val_fraction", 0.1)),
        seed=seed,
    )
    inf_loaders = {k: InfiniteLoader(v.train) for k, v in loaders.items()}

    model = Supernet(macro=macro).to(device)
    model.train()

    train_cfg = cfg["train"]
    steps = int(train_cfg.get("steps", 1000))
    lr = float(train_cfg.get("lr", 0.05))
    momentum = float(train_cfg.get("momentum", 0.9))
    weight_decay = float(train_cfg.get("weight_decay", 5e-4))
    log_every = int(train_cfg.get("log_every", 50))
    ds_w = train_cfg.get("dataset_weights", {"svhn": 1.0, "cifar10": 1.0, "cifar100": 1.0})
    dataset_weights: dict[DatasetId, float] = {k: float(v) for k, v in ds_w.items()}  # type: ignore[assignment]

    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    jsonl = JsonlLogger(run_paths.run_dir / "train_log.jsonl")
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for step in range(1, steps + 1):
        dataset_id = _sample_dataset_id(rng, dataset_weights)
        images, targets = next(inf_loaders[dataset_id])
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        enc = space.random_encoding(rng)
        logits = model.forward_logits(images, dataset_id=dataset_id, enc=enc)
        loss = criterion(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            acc = accuracy_top1(logits, targets)

        loss_meter.update(float(loss.item()), n=int(targets.numel()))
        acc_meter.update(float(acc), n=int(targets.numel()))

        if step % log_every == 0 or step == 1 or step == steps:
            log_kv(step=step, loss=loss_meter.avg, acc=acc_meter.avg, dataset=dataset_id)
            jsonl.write({"step": step, "loss": loss_meter.avg, "acc": acc_meter.avg, "dataset": dataset_id})

    ckpt_path = run_paths.run_dir / "supernet.pt"
    torch.save({"macro": macro, "model": model.state_dict(), "seed": seed}, ckpt_path)
    return SupernetTrainResult(checkpoint_path=ckpt_path)


def load_supernet_checkpoint(path: str | Path, device: torch.device | None = None) -> Supernet:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    macro: MacroSpec = ckpt["macro"]
    model = Supernet(macro=macro).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    return model
