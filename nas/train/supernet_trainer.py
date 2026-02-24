from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from nas.models.supernet import Supernet
from nas.spaces.cifar_space import CifarSearchSpace, OP_IDS_ALL, OP_IDS_NO_SKIP
from nas.spaces.encoding import DatasetId, MacroSpec
from nas.train.dataloaders import InfiniteLoader, build_dataloaders
from nas.utils.config import get, resolve_run_paths
from nas.utils.logging import JsonlLogger, log_kv
from nas.utils.metrics import AverageMeter, accuracy_top1
from nas.utils.seed import set_seed


@dataclass(frozen=True)
class SupernetTrainResult:
    checkpoint_path: Path


@dataclass(frozen=True)
class GateConfig:
    enabled: bool = False
    temp_start: float = 2.0
    temp_end: float = 0.3
    warmup_steps: int = 0
    gumbel: bool = True
    latency_reg_lambda: float = 0.0
    latency_target_ms: float = 0.0
    se_temp: float = 1.0
    lr_scale: float = 1.0


def _macro_from_cfg(cfg: dict[str, Any]) -> MacroSpec:
    space = cfg["space"]
    return MacroSpec(
        stem_out=int(space["stem_out"]),
        stage_blocks=tuple(int(x) for x in space["stage_blocks"]),
        stage_base_channels=tuple(int(x) for x in space["stage_base_channels"]),
        stage_downsample=tuple(bool(x) for x in space["stage_downsample"]),
        width_multipliers=tuple(float(x) for x in space.get("width_multipliers", (1.0, 1.25, 1.5, 2.0))),
    )


def _stage_in_hw(macro: MacroSpec) -> list[int]:
    hw = 32
    out: list[int] = []
    for s in range(len(macro.stage_blocks)):
        out.append(hw)
        if macro.stage_downsample[s]:
            hw = hw // 2
    return out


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


def _valid_ops_for_position(*, stride: int, cin: int, cout: int) -> tuple[int, ...]:
    if stride == 1 and cin == cout:
        return OP_IDS_ALL
    return OP_IDS_NO_SKIP


def _op_from_id(op_id: int) -> tuple[str, int, int]:
    if op_id == 1:
        return "conv", 3, 1
    if op_id == 2:
        return "conv", 5, 1
    if op_id in {3, 4, 5}:
        return "mbconv", 3, {3: 2, 4: 4, 5: 6}[op_id]
    if op_id in {6, 7, 8}:
        return "mbconv", 5, {6: 2, 7: 4, 8: 6}[op_id]
    return "skip", 1, 1


def _proxy_block_latency_ms(*, op_id: int, cin: int, cout: int, h: int, w: int, stride: int, se: int) -> float:
    if cin <= 0 or cout <= 0 or h <= 0 or w <= 0:
        return 0.0
    kind, k, exp = _op_from_id(int(op_id))
    pad = int(k) // 2
    s = max(1, int(stride))
    oh = (int(h) + 2 * pad - int(k)) // s + 1
    if oh <= 0:
        return 0.0
    ow = (int(w) + 2 * pad - int(k)) // s + 1
    if ow <= 0:
        return 0.0

    cin_f = float(cin)
    cout_f = float(cout)
    if kind == "conv":
        flops = cin_f * cout_f * float(k * k) * float(oh * ow)
    elif kind == "mbconv":
        mid = cin_f * float(exp)
        flops = cin_f * mid * float(oh * ow)
        flops += mid * float(k * k) * float(oh * ow)
        flops += mid * cout_f * float(oh * ow)
        if int(se) == 1:
            hidden = max(1.0, mid / 4.0)
            flops += mid * hidden + hidden * mid
    else:
        flops = 0.0
    return flops / 1e9


def _expected_latency_ms(
    *,
    logits: torch.Tensor,
    se_logits: torch.Tensor,
    cin: int,
    cout: int,
    h: int,
    w: int,
    stride: int,
    temperature: float,
    valid_ops: tuple[int, ...],
    se_temp: float,
) -> torch.Tensor:
    if not valid_ops:
        return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)

    valid_mask = torch.full((len(OP_IDS_ALL),), float("-inf"), device=logits.device, dtype=logits.dtype)
    valid_idx = torch.as_tensor(valid_ops, device=logits.device)
    valid_mask[valid_idx] = 0.0
    probs = torch.softmax((logits + valid_mask) / max(1e-6, float(temperature)), dim=0)
    se_probs = torch.softmax(se_logits / max(1e-6, float(se_temp)), dim=0)

    out = torch.zeros((), device=logits.device, dtype=logits.dtype)
    for op_id in valid_ops:
        op_id_int = int(op_id)
        if op_id_int == 0:
            continue
        if op_id_int in {1, 2}:
            out = out + probs[op_id_int] * float(
                _proxy_block_latency_ms(op_id=op_id_int, cin=cin, cout=cout, h=h, w=w, stride=stride, se=0)
            )
        else:
            lat_no = float(
                _proxy_block_latency_ms(op_id=op_id_int, cin=cin, cout=cout, h=h, w=w, stride=stride, se=0)
            )
            lat_se = float(
                _proxy_block_latency_ms(op_id=op_id_int, cin=cin, cout=cout, h=h, w=w, stride=stride, se=1)
            )
            out = out + probs[op_id_int] * (se_probs[0] * lat_no + se_probs[1] * lat_se)
    return out


def _mask_logits(logits: torch.Tensor, valid_ops: tuple[int, ...]) -> torch.Tensor:
    masked = logits.clone()
    all_idx = torch.arange(masked.numel(), device=masked.device)
    invalid = torch.ones_like(masked, dtype=torch.bool)
    invalid[torch.as_tensor(valid_ops, device=masked.device)] = False
    masked[invalid] = float("-inf")
    return masked


def _sample_st_gumbel_softmax(logits: torch.Tensor, temperature: float, hard: bool) -> torch.Tensor:
    y_soft = F.gumbel_softmax(logits.unsqueeze(0), tau=max(1e-6, float(temperature)), hard=False, dim=-1)[0]
    if not hard:
        return y_soft
    idx = torch.argmax(y_soft).detach()
    y_hard = torch.zeros_like(y_soft)
    y_hard[idx] = 1.0
    return (y_hard - y_soft).detach() + y_soft


class GateController(nn.Module):
    def __init__(self, num_blocks: int, device: torch.device) -> None:
        super().__init__()
        self.op_logits = nn.Parameter(torch.zeros(num_blocks, len(OP_IDS_ALL), device=device))
        self.se_logits = nn.Parameter(torch.zeros(num_blocks, 2, device=device))

    def temperature(self, *, step: int, total_steps: int, cfg: GateConfig) -> float:
        if total_steps <= 0:
            return float(cfg.temp_end)
        if step <= int(cfg.warmup_steps):
            return float(cfg.temp_start)
        progress = float(step - int(cfg.warmup_steps)) / float(max(1, total_steps - int(cfg.warmup_steps)))
        progress = min(1.0, max(0.0, progress))
        if cfg.temp_end <= 0:
            return float(cfg.temp_end)
        return float(cfg.temp_start * ((cfg.temp_end / cfg.temp_start) ** progress))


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

    train_cfg_raw = cfg.get("train", {})
    if not isinstance(train_cfg_raw, dict):
        train_cfg_raw = {}
    gate_cfg_raw = dict(train_cfg_raw.get("gating", {})) if isinstance(train_cfg_raw, dict) else {}
    gate_cfg = GateConfig(
        enabled=bool(gate_cfg_raw.get("enabled", False)),
        temp_start=float(gate_cfg_raw.get("temp_start", 2.0)),
        temp_end=float(gate_cfg_raw.get("temp_end", 0.3)),
        warmup_steps=max(0, int(gate_cfg_raw.get("warmup_steps", 0))),
        gumbel=bool(gate_cfg_raw.get("gumbel", True)),
        latency_reg_lambda=float(gate_cfg_raw.get("latency_reg_lambda", 0.0)),
        latency_target_ms=float(gate_cfg_raw.get("latency_target_ms", 0.0)),
        se_temp=float(gate_cfg_raw.get("se_temp", 1.0)),
        lr_scale=float(gate_cfg_raw.get("lr_scale", 1.0)),
    )

    gate = GateController(num_blocks=int(sum(macro.stage_blocks)), device=device) if gate_cfg.enabled else None

    train_cfg = cfg["train"]
    steps = int(train_cfg.get("steps", 1000))
    lr = float(train_cfg.get("lr", 0.05))
    momentum = float(train_cfg.get("momentum", 0.9))
    weight_decay = float(train_cfg.get("weight_decay", 5e-4))
    log_every = int(train_cfg.get("log_every", 50))
    ds_w = train_cfg.get("dataset_weights", {"svhn": 1.0, "cifar10": 1.0, "cifar100": 1.0})
    dataset_weights: dict[DatasetId, float] = {k: float(v) for k, v in ds_w.items()}  # type: ignore[assignment]

    opt_params = [{"params": model.parameters(), "lr": lr}]
    if gate is not None:
        opt_params.append({"params": gate.parameters(), "lr": max(1e-8, lr * float(gate_cfg.lr_scale))})
    optimizer = optim.SGD(opt_params, momentum=momentum, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    jsonl = JsonlLogger(run_paths.run_dir / "train_log.jsonl")
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    stage_in = _stage_in_hw(macro)

    for step in range(1, steps + 1):
        dataset_id = _sample_dataset_id(rng, dataset_weights)
        images, targets = next(inf_loaders[dataset_id])
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        enc = space.random_encoding(rng)
        logits = model.forward_logits(images, dataset_id=dataset_id, enc=enc)
        lat_proxy_ms = 0.0
        lat_reg = torch.tensor(0.0, device=device, dtype=torch.float32)

        if gate is not None:
            op_weights_map: dict[tuple[int, int], torch.Tensor] = {}
            se_weights_map: dict[tuple[int, int], torch.Tensor] = {}
            lat_terms: list[torch.Tensor] = []

            block_idx = 0
            prev_out = int(macro.stem_out)
            for s, _ in enumerate(macro.stage_blocks):
                out_ch = int(enc.stage_widths[s].out_channels)
                for b in range(int(macro.stage_blocks[s])):
                    stride = 2 if (macro.stage_downsample[s] and b == 0) else 1
                    cin = prev_out if b == 0 else out_ch
                    cout = out_ch
                    block_in_hw = stage_in[s] if b == 0 else (stage_in[s] // 2 if macro.stage_downsample[s] else stage_in[s])
                    h = int(block_in_hw)
                    w = int(block_in_hw)
                    valid_ops = _valid_ops_for_position(stride=stride, cin=cin, cout=cout)
                    if not valid_ops:
                        valid_ops = OP_IDS_NO_SKIP

                    op_logits = _mask_logits(gate.op_logits[block_idx], valid_ops)
                    temp = gate.temperature(step=step, total_steps=steps, cfg=gate_cfg)
                    op_weights = _sample_st_gumbel_softmax(op_logits, temperature=temp, hard=bool(gate_cfg.gumbel))
                    sel_op = int(torch.argmax(op_weights).item())

                    if sel_op in {3, 4, 5, 6, 7, 8}:
                        se_weights = _sample_st_gumbel_softmax(gate.se_logits[block_idx], temperature=gate_cfg.se_temp, hard=True)
                    else:
                        se_weights = torch.zeros(2, device=device, dtype=op_weights.dtype)
                        se_weights[0] = 1.0

                    op_weights_map[(s, b)] = op_weights
                    se_weights_map[(s, b)] = se_weights
                    lat_terms.append(
                        _expected_latency_ms(
                            logits=op_logits,
                            se_logits=gate.se_logits[block_idx],
                            cin=cin,
                            cout=cout,
                            h=h,
                            w=w,
                            stride=stride,
                            temperature=temp,
                            valid_ops=valid_ops,
                            se_temp=gate_cfg.se_temp,
                        )
                    )

                    if b == macro.stage_blocks[s] - 1:
                        prev_out = out_ch
                    block_idx += 1

            logits = model.forward_logits(images, dataset_id=dataset_id, enc=enc, op_weights=op_weights_map, se_weights=se_weights_map)
            expected_lat = sum(lat_terms, start=torch.tensor(0.0, device=device, dtype=torch.float32))
            lat_proxy_ms = float(expected_lat.item()) if len(lat_terms) > 0 else 0.0

            if gate_cfg.latency_reg_lambda > 0 and gate_cfg.latency_target_ms > 0:
                lat_reg = torch.tensor(gate_cfg.latency_reg_lambda, device=device) * torch.log1p(
                    expected_lat / max(1e-3, float(gate_cfg.latency_target_ms))
                )

        if gate is not None:
            loss = criterion(logits, targets) + lat_reg
            lat_reg_value = float(lat_reg.item())
        else:
            loss = criterion(logits, targets)
            lat_reg_value = 0.0

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            acc = accuracy_top1(logits, targets)

        loss_meter.update(float(loss.item()), n=int(targets.numel()))
        acc_meter.update(float(acc), n=int(targets.numel()))

        if step % log_every == 0 or step == 1 or step == steps:
            log_kv(
                step=step,
                loss=loss_meter.avg,
                acc=acc_meter.avg,
                dataset=dataset_id,
                lat_proxy_ms=lat_proxy_ms,
                lat_reg=lat_reg_value,
                gate_enabled=gate is not None,
            )
            jsonl.write(
                {
                    "step": step,
                    "loss": loss_meter.avg,
                    "acc": acc_meter.avg,
                    "dataset": dataset_id,
                    "lat_proxy_ms": lat_proxy_ms,
                    "lat_reg": lat_reg_value,
                    "gate_enabled": gate is not None,
                }
            )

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
