from __future__ import annotations

import argparse
import random
from typing import Any

from nas.latency.lut_store import LutRow, append_rows_csv
from nas.latency.trt_bench import TrtBenchConfig, bench_block
from nas.spaces.cifar_space import CifarSearchSpace
from nas.spaces.encoding import MacroSpec
from nas.utils.config import get, load_config, resolve_run_paths
from nas.utils.logging import JsonlLogger, log_kv
from nas.utils.seed import set_seed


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
    in_list: list[int] = []
    for s in range(len(macro.stage_blocks)):
        in_list.append(hw)
        if macro.stage_downsample[s]:
            hw = hw // 2
    return in_list


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(get(cfg, "seed", 0))
    set_seed(seed)
    rng = random.Random(seed)

    run_paths = resolve_run_paths(cfg)

    macro = _macro_from_cfg(cfg)
    space = CifarSearchSpace(macro=macro)

    lat_cfg = cfg["latency"]
    bench_cfg = TrtBenchConfig(
        fp16=bool(lat_cfg.get("fp16", True)),
        warmup_iters=int(lat_cfg.get("warmup_iters", 200)),
        measure_iters=int(lat_cfg.get("measure_iters", 1000)),
        workspace_mb=int(lat_cfg.get("workspace_mb", 1024)),
    )

    sample_count = int(lat_cfg.get("sample_count", 100))
    lut_csv = str(lat_cfg.get("lut_csv", str(run_paths.run_dir / "latency_lut.csv")))
    context = str(
        lat_cfg.get(
            "context",
            (
                "build_lut|source=build|dtype={dtype}|ws={ws}|warmup={warmup}|measure={measure}|run={run}"
                .format(
                    dtype="fp16" if bench_cfg.fp16 else "fp32",
                    ws=int(bench_cfg.workspace_mb),
                    warmup=int(bench_cfg.warmup_iters),
                    measure=int(bench_cfg.measure_iters),
                    run=run_paths.run_dir.name,
                )
            ),
        )
    )

    stage_in = _stage_in_hw(macro)
    jsonl = JsonlLogger(run_paths.run_dir / "lut_build.jsonl")

    rows: list[LutRow] = []
    for i in range(sample_count):
        enc = space.random_encoding(rng)

        s = rng.randrange(len(macro.stage_blocks))
        b = rng.randrange(macro.stage_blocks[s])
        tok = next(t for t in enc.blocks if t.stage_index == s and t.block_index == b)

        stride = 2 if (macro.stage_downsample[s] and b == 0) else 1
        block_in_hw = stage_in[s] if b == 0 else (stage_in[s] // 2 if macro.stage_downsample[s] else stage_in[s])
        h = w = int(block_in_hw)

        cout = int(enc.stage_widths[s].out_channels)
        if s == 0 and b == 0:
            cin = int(macro.stem_out)
        elif b == 0:
            cin = int(enc.stage_widths[s - 1].out_channels)
        else:
            cin = int(cout)

        op_id = int(tok.op_id)
        se = int(tok.se)
        if op_id == 0:
            continue
        if op_id == 1:
            kind, k, exp, se = "conv", 3, 1, 0
        elif op_id == 2:
            kind, k, exp, se = "conv", 5, 1, 0
        else:
            kind = "mbconv"
            k = 3 if op_id in {3, 4, 5} else 5
            exp = {3: 2, 4: 4, 5: 6, 6: 2, 7: 4, 8: 6}[op_id]

        try:
            stats = bench_block(kind=kind, cin=cin, cout=cout, h=h, w=w, k=k, stride=stride, exp=exp, se=se, cfg=bench_cfg)
        except Exception as exc:
            log_kv(
                event="build_lut_fail",
                idx=i,
                kind=kind,
                op_id=op_id,
                cin=cin,
                cout=cout,
                h=h,
                w=w,
                stride=stride,
                error=str(exc),
            )
            continue
        row = LutRow(
            kind=kind,
            op_id=op_id,
            cin=cin,
            cout=cout,
            h=h,
            w=w,
            k=k,
            stride=stride,
            exp=exp,
            se=se,
            dtype="fp16" if bench_cfg.fp16 else "fp32",
            latency_ms_mean=float(stats["latency_ms_mean"]),
            latency_ms_p50=float(stats["latency_ms_p50"]),
            latency_ms_p90=float(stats["latency_ms_p90"]),
            latency_ms_std=float(stats.get("latency_ms_std", 0.0)),
            sample_count=1,
            gpu=str(stats["gpu"]),
            trt_version=str(stats["trt_version"]),
            context=context,
            sample_id=f"build_{i}",
        )
        rows.append(row)

        log_kv(i=i, kind=kind, op_id=op_id, cin=cin, cout=cout, hw=h, stride=stride, mean_ms=row.latency_ms_mean)
        jsonl.write({**row.__dict__})

    append_rows_csv(lut_csv, rows, deduplicate=True)
    log_kv(lut_csv=lut_csv, rows=len(rows), sample_count=sample_count, failed=sample_count - len(rows))


if __name__ == "__main__":
    main()
