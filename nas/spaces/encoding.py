from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict


DatasetId = Literal["svhn", "cifar10", "cifar100"]
OpType = Literal["skip", "conv", "mbconv"]


def round_to_multiple(value: int, multiple: int) -> int:
    return int(((value + multiple - 1) // multiple) * multiple)


def make_divisible(value: int, divisor: int = 8) -> int:
    return round_to_multiple(int(value), divisor)


@dataclass(frozen=True)
class StemSpec:
    out_channels: int
    kernel: int = 3
    stride: int = 1


@dataclass(frozen=True)
class BlockSpec:
    op: OpType
    kernel: int | None
    expansion: int | None
    se: bool | None
    out_channels: int
    stride: int


@dataclass(frozen=True)
class StageSpec:
    index: int
    out_channels: int
    num_blocks: int
    downsample: bool
    blocks: tuple[BlockSpec, ...]


@dataclass(frozen=True)
class HeadSpec:
    type: str
    num_classes: dict[DatasetId, int]


@dataclass(frozen=True)
class ArchSpec:
    version: int
    stem: StemSpec
    stages: tuple[StageSpec, ...]
    head: HeadSpec


@dataclass(frozen=True)
class MacroSpec:
    stem_out: int
    stage_blocks: tuple[int, ...]
    stage_base_channels: tuple[int, ...]
    stage_downsample: tuple[bool, ...]
    width_multipliers: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)

    def stage_out_channels(self, stage_index: int, width_mult: float) -> int:
        base = self.stage_base_channels[stage_index]
        return make_divisible(int(round(base * width_mult)), 8)


@dataclass(frozen=True)
class StageWidthToken:
    stage_index: int
    width_mult: float
    out_channels: int


@dataclass(frozen=True)
class BlockToken:
    stage_index: int
    block_index: int
    op_id: int
    se: int = 0


@dataclass(frozen=True)
class ArchEncoding:
    version: int
    macro: MacroSpec
    stage_widths: tuple[StageWidthToken, ...]
    blocks: tuple[BlockToken, ...]


def encoding_to_dict(enc: ArchEncoding) -> dict[str, Any]:
    d = asdict(enc)
    d["macro"]["stage_blocks"] = list(enc.macro.stage_blocks)
    d["macro"]["stage_base_channels"] = list(enc.macro.stage_base_channels)
    d["macro"]["stage_downsample"] = list(enc.macro.stage_downsample)
    d["macro"]["width_multipliers"] = list(enc.macro.width_multipliers)
    return d


def encoding_from_dict(d: dict[str, Any]) -> ArchEncoding:
    if int(d.get("version", 0)) != 1:
        raise ValueError(f"Unsupported ArchEncoding version: {d.get('version')}")
    macro_d = d["macro"]
    macro = MacroSpec(
        stem_out=int(macro_d["stem_out"]),
        stage_blocks=tuple(int(x) for x in macro_d["stage_blocks"]),
        stage_base_channels=tuple(int(x) for x in macro_d["stage_base_channels"]),
        stage_downsample=tuple(bool(x) for x in macro_d["stage_downsample"]),
        width_multipliers=tuple(float(x) for x in macro_d.get("width_multipliers", (1.0, 1.25, 1.5, 2.0))),
    )
    stage_widths = tuple(
        StageWidthToken(
            stage_index=int(x["stage_index"]),
            width_mult=float(x["width_mult"]),
            out_channels=int(x["out_channels"]),
        )
        for x in d["stage_widths"]
    )
    blocks = tuple(
        BlockToken(
            stage_index=int(x["stage_index"]),
            block_index=int(x["block_index"]),
            op_id=int(x["op_id"]),
            se=int(x.get("se", 0)),
        )
        for x in d["blocks"]
    )
    return ArchEncoding(version=1, macro=macro, stage_widths=stage_widths, blocks=blocks)


def save_encoding_json(enc: ArchEncoding, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(encoding_to_dict(enc), f, ensure_ascii=False, indent=2)


def load_encoding_json(path: str | Path) -> ArchEncoding:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict):
        raise ValueError(f"Invalid encoding JSON: {path}")
    return encoding_from_dict(d)


class EvalMetrics(TypedDict, total=False):
    acc_svhn: float
    acc_cifar10: float
    acc_cifar100: float
    acc_mean: float
    acc_min: float
    latency_pred_ms: float

