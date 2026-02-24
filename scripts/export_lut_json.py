from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nas.latency.lut_store import LutRow, load_rows_csv


def _safe_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0, "p90": 0.0}
    sorted_values = sorted(values)
    n = len(sorted_values)

    def percentile(p: float) -> float:
        if n == 1:
            return sorted_values[0]
        idx = (n - 1) * p
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac

    return {
        "min": float(sorted_values[0]),
        "max": float(sorted_values[-1]),
        "mean": float(mean(sorted_values)),
        "median": float(median(sorted_values)),
        "p90": float(percentile(0.9)),
    }


def _row_to_dict(row: LutRow) -> dict[str, Any]:
    return {
        "kind": row.kind,
        "op_id": int(row.op_id),
        "cin": int(row.cin),
        "cout": int(row.cout),
        "h": int(row.h),
        "w": int(row.w),
        "k": int(row.k),
        "stride": int(row.stride),
        "exp": int(row.exp),
        "se": int(row.se),
        "dtype": row.dtype,
        "latency_ms_mean": float(row.latency_ms_mean),
        "latency_ms_p50": float(row.latency_ms_p50),
        "latency_ms_p90": float(row.latency_ms_p90),
        "latency_ms_std": float(row.latency_ms_std),
        "sample_count": int(row.sample_count),
        "gpu": row.gpu,
        "trt_version": row.trt_version,
        "context": row.context,
        "sample_id": row.sample_id,
    }


def _reduce_rows(rows: list[LutRow]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[LutRow]] = defaultdict(list)
    for row in rows:
        key = (
            row.kind,
            int(row.op_id),
            int(row.cin),
            int(row.cout),
            int(row.h),
            int(row.w),
            int(row.k),
            int(row.stride),
            int(row.exp),
            int(row.se),
            row.dtype,
        )
        grouped[str(key)] += [row]

    summary: list[dict[str, Any]] = []
    for key, group in grouped.items():
        means = [float(r.latency_ms_mean) for r in group]
        stats = _safe_stats(means)
        summary.append(
            {
                "group_key": key,
                "kind": group[0].kind,
                "op_id": int(group[0].op_id),
                "cin": int(group[0].cin),
                "cout": int(group[0].cout),
                "h": int(group[0].h),
                "w": int(group[0].w),
                "k": int(group[0].k),
                "stride": int(group[0].stride),
                "exp": int(group[0].exp),
                "se": int(group[0].se),
                "dtype": group[0].dtype,
                "sample_count": int(sum(int(r.sample_count) for r in group)),
                "rows": len(group),
                "latency_mean_stats": stats,
                "contexts": sorted({str(r.context) for r in group}),
            }
        )
    summary.sort(key=lambda item: item["group_key"])
    return {"rows": summary}


def _export(
    csv_path: Path,
    output: Path,
    aggregate: bool,
) -> dict[str, Any]:
    rows = load_rows_csv(csv_path)
    row_payload = [_row_to_dict(r) for r in rows]
    payload: dict[str, Any] = {
        "source_csv": str(csv_path),
        "total_rows": len(rows),
    }
    payload["rows"] = row_payload
    if aggregate:
        payload["aggregated"] = _reduce_rows(rows)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="输入 latency_lut.csv 路径")
    parser.add_argument("--output", required=True, help="输出 json 路径")
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="输出按算子维度汇总块（用于分析时做降噪和分组）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = _export(
        csv_path=Path(args.input),
        output=Path(args.output),
        aggregate=bool(args.aggregate),
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
