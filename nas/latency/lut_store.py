from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


LUT_FIELDS = (
    "kind",
    "op_id",
    "cin",
    "cout",
    "h",
    "w",
    "k",
    "stride",
    "exp",
    "se",
    "dtype",
    "latency_ms_mean",
    "latency_ms_p50",
    "latency_ms_p90",
    "latency_ms_std",
    "sample_count",
    "gpu",
    "trt_version",
    "context",
    "sample_id",
)


@dataclass(frozen=True)
class LutRow:
    kind: str
    op_id: int
    cin: int
    cout: int
    h: int
    w: int
    k: int
    stride: int
    exp: int
    se: int
    dtype: str
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p90: float
    latency_ms_std: float
    sample_count: int
    gpu: str
    trt_version: str
    context: str = ""
    sample_id: str = ""

    def key(self) -> tuple[Any, ...]:
        return (
            self.kind,
            int(self.op_id),
            int(self.cin),
            int(self.cout),
            int(self.h),
            int(self.w),
            int(self.k),
            int(self.stride),
            int(self.exp),
            int(self.se),
            str(self.dtype),
        )


def _dedup_key(row: LutRow) -> tuple[Any, ...]:
    if str(row.sample_id):
        return row.key() + (str(row.context), str(row.sample_id))
    if str(row.context):
        return row.key() + (str(row.context),)
    return row.key()


def append_rows_csv(
    path: str | Path,
    rows: Iterable[LutRow],
    *,
    deduplicate: bool = False,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    seen = {_dedup_key(r) for r in load_rows_csv(path)} if deduplicate else set()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LUT_FIELDS)
        if not exists:
            w.writeheader()
        for r in rows:
            if deduplicate:
                key = _dedup_key(r)
                if key in seen:
                    continue
                seen.add(key)
            w.writerow(
                {
                    "kind": r.kind,
                    "op_id": int(r.op_id),
                    "cin": int(r.cin),
                    "cout": int(r.cout),
                    "h": int(r.h),
                    "w": int(r.w),
                    "k": int(r.k),
                    "stride": int(r.stride),
                    "exp": int(r.exp),
                    "se": int(r.se),
                    "dtype": str(r.dtype),
                    "latency_ms_mean": float(r.latency_ms_mean),
                    "latency_ms_p50": float(r.latency_ms_p50),
                    "latency_ms_p90": float(r.latency_ms_p90),
                    "latency_ms_std": float(r.latency_ms_std),
                    "sample_count": int(r.sample_count),
                    "gpu": r.gpu,
                    "trt_version": r.trt_version,
                    "context": str(r.context),
                    "sample_id": str(r.sample_id),
                }
            )


def load_rows_csv(path: str | Path) -> list[LutRow]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[LutRow] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(
                LutRow(
                    kind=str(row["kind"]),
                    op_id=int(row["op_id"]),
                    cin=int(row["cin"]),
                    cout=int(row["cout"]),
                    h=int(row["h"]),
                    w=int(row["w"]),
                    k=int(row["k"]),
                    stride=int(row["stride"]),
                    exp=int(row["exp"]),
                    se=int(row["se"]),
                    dtype=str(row["dtype"]),
                    latency_ms_mean=float(row["latency_ms_mean"]),
                    latency_ms_p50=float(row["latency_ms_p50"]),
                    latency_ms_p90=float(row["latency_ms_p90"]),
                    latency_ms_std=float(row.get("latency_ms_std", 0.0)),
                    sample_count=int(float(row.get("sample_count", 1))),
                    gpu=str(row.get("gpu", "")),
                    trt_version=str(row.get("trt_version", "")),
                    context=str(row.get("context", "")),
                    sample_id=str(row.get("sample_id", "")),
                )
            )
    return rows
