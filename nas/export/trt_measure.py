from __future__ import annotations

from pathlib import Path
from typing import Any

from nas.latency.trt_bench import TrtBenchConfig, bench_engine


class TrtMeasureError(RuntimeError):
    pass


def _trt() -> Any:
    try:
        import tensorrt as trt  # type: ignore
    except ModuleNotFoundError as exc:
        raise TrtMeasureError("TensorRT python bindings not found.") from exc
    return trt


def measure_engine_file(
    *,
    engine_path: str | Path,
    input_shape: tuple[int, int, int, int] = (1, 3, 32, 32),
    warmup_iters: int = 200,
    measure_iters: int = 1000,
) -> dict[str, float]:
    trt = _trt()
    engine_path = Path(engine_path)

    TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise TrtMeasureError(f"Failed to deserialize engine: {engine_path}")

    return bench_engine(engine, input_shape=input_shape, warmup_iters=warmup_iters, measure_iters=measure_iters)

