from __future__ import annotations

from pathlib import Path
from typing import Any


class TrtBuildError(RuntimeError):
    pass


def _trt() -> Any:
    try:
        import tensorrt as trt  # type: ignore
    except ModuleNotFoundError as exc:
        raise TrtBuildError("TensorRT python bindings not found.") from exc
    return trt


def build_engine_from_onnx(
    *,
    onnx_path: str | Path,
    engine_path: str | Path,
    fp16: bool = True,
    workspace_mb: int = 1024,
) -> Path:
    trt = _trt()
    onnx_path = Path(onnx_path)
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)

    TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    ok = parser.parse_from_file(str(onnx_path))
    if not ok:
        errors = []
        for i in range(parser.num_errors):
            errors.append(str(parser.get_error(i)))
        raise TrtBuildError("ONNX parse failed:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) * (1 << 20))
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise TrtBuildError("Failed to build serialized engine.")

    engine_path.write_bytes(memoryview(serialized).tobytes())
    return engine_path
