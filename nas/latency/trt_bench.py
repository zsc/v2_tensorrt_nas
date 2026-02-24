from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class TrtBenchError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrtBenchConfig:
    fp16: bool = True
    warmup_iters: int = 200
    measure_iters: int = 1000
    workspace_mb: int = 1024


def _trt() -> Any:
    try:
        import tensorrt as trt  # type: ignore
    except ModuleNotFoundError as exc:
        raise TrtBenchError("TensorRT python bindings not found. Install tensorrt.") from exc
    return trt


def _cuda() -> Any:
    try:
        import pycuda.driver as cuda  # type: ignore
        import pycuda.autoinit  # noqa: F401
    except ModuleNotFoundError as exc:
        raise TrtBenchError("pycuda not found. Install pycuda.") from exc
    return cuda


def get_gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except ModuleNotFoundError:
        pass
    cuda = _cuda()
    return str(cuda.Device(0).name())


def _dtype(fp16: bool) -> tuple[Any, np.dtype, str]:
    trt = _trt()
    if fp16:
        return trt.DataType.HALF, np.float16, "fp16"
    return trt.DataType.FLOAT, np.float32, "fp32"


def _bytes_per_elem(engine: Any, tensor_name: str) -> int:
    trt = _trt()
    dt = engine.get_tensor_dtype(tensor_name)
    if dt == trt.DataType.HALF:
        return 2
    if dt == trt.DataType.FLOAT:
        return 4
    if dt == trt.DataType.INT8:
        return 1
    if dt == trt.DataType.INT32:
        return 4
    return int(dt.itemsize)


def _conv_out_dim(in_dim: int, k: int, stride: int, pad: int) -> int:
    return (in_dim + 2 * pad - k) // stride + 1


def _build_engine_conv(*, cin: int, cout: int, h: int, w: int, k: int, stride: int, cfg: TrtBenchConfig) -> Any:
    trt = _trt()
    TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(cfg.workspace_mb) * (1 << 20))

    trt_dtype, np_dtype, _ = _dtype(cfg.fp16)
    input_tensor = network.add_input("input", trt_dtype, (1, int(cin), int(h), int(w)))
    w_conv = np.random.randn(int(cout), int(cin), int(k), int(k)).astype(np_dtype)
    conv = network.add_convolution_nd(input_tensor, int(cout), (int(k), int(k)), w_conv, None)
    conv.stride_nd = (int(stride), int(stride))
    conv.padding_nd = (int(k) // 2, int(k) // 2)
    relu = network.add_activation(conv.get_output(0), trt.ActivationType.RELU)
    relu.get_output(0).name = "output"
    network.mark_output(relu.get_output(0))

    if cfg.fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise TrtBenchError("Failed to build serialized TensorRT network (conv).")
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(memoryview(serialized).tobytes())
    if engine is None:
        raise TrtBenchError("Failed to deserialize TensorRT engine (conv).")
    return engine


def _build_engine_mbconv(
    *,
    cin: int,
    cout: int,
    h: int,
    w: int,
    k: int,
    stride: int,
    exp: int,
    se: int,
    cfg: TrtBenchConfig,
) -> Any:
    trt = _trt()
    TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(cfg.workspace_mb) * (1 << 20))

    trt_dtype, np_dtype, _ = _dtype(cfg.fp16)
    input_tensor = network.add_input("input", trt_dtype, (1, int(cin), int(h), int(w)))

    mid = int(cin) * int(exp)

    # expand 1x1
    w1 = np.random.randn(mid, int(cin), 1, 1).astype(np_dtype)
    expand = network.add_convolution_nd(input_tensor, mid, (1, 1), w1, None)
    relu1 = network.add_activation(expand.get_output(0), trt.ActivationType.RELU)

    # depthwise kxk
    w_dw = np.random.randn(mid, 1, int(k), int(k)).astype(np_dtype)
    dw = network.add_convolution_nd(relu1.get_output(0), mid, (int(k), int(k)), w_dw, None)
    dw.stride_nd = (int(stride), int(stride))
    dw.padding_nd = (int(k) // 2, int(k) // 2)
    dw.num_groups = mid
    relu2 = network.add_activation(dw.get_output(0), trt.ActivationType.RELU)
    body = relu2.get_output(0)

    # optional SE (approx with convs)
    if int(se) == 1:
        pad = int(k) // 2
        oh = _conv_out_dim(int(h), int(k), int(stride), pad)
        ow = _conv_out_dim(int(w), int(k), int(stride), pad)
        pool = network.add_pooling_nd(body, trt.PoolingType.AVERAGE, (int(oh), int(ow)))
        pool.stride_nd = (int(oh), int(ow))
        pool.padding_nd = (0, 0)

        hidden = max(1, mid // 4)
        w_r = np.random.randn(hidden, mid, 1, 1).astype(np_dtype)
        b_r = np.random.randn(hidden).astype(np_dtype)
        se_r = network.add_convolution_nd(pool.get_output(0), hidden, (1, 1), w_r, b_r)
        se_r_relu = network.add_activation(se_r.get_output(0), trt.ActivationType.RELU)

        w_e = np.random.randn(mid, hidden, 1, 1).astype(np_dtype)
        b_e = np.random.randn(mid).astype(np_dtype)
        se_e = network.add_convolution_nd(se_r_relu.get_output(0), mid, (1, 1), w_e, b_e)
        se_sig = network.add_activation(se_e.get_output(0), trt.ActivationType.SIGMOID)

        gated = network.add_elementwise(body, se_sig.get_output(0), trt.ElementWiseOperation.PROD)
        body = gated.get_output(0)

    # project 1x1
    w2 = np.random.randn(int(cout), mid, 1, 1).astype(np_dtype)
    proj = network.add_convolution_nd(body, int(cout), (1, 1), w2, None)
    out = proj.get_output(0)

    # residual
    if int(stride) == 1 and int(cin) == int(cout):
        add = network.add_elementwise(out, input_tensor, trt.ElementWiseOperation.SUM)
        out = add.get_output(0)

    out.name = "output"
    network.mark_output(out)

    if cfg.fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise TrtBenchError("Failed to build serialized TensorRT network (mbconv).")
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(memoryview(serialized).tobytes())
    if engine is None:
        raise TrtBenchError("Failed to deserialize TensorRT engine (mbconv).")
    return engine


def bench_engine(engine: Any, *, input_shape: tuple[int, int, int, int], warmup_iters: int, measure_iters: int) -> dict[str, float]:
    trt = _trt()
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise TrtBenchError("torch not found. Install torch to benchmark TensorRT engines.") from exc

    if not torch.cuda.is_available():
        raise TrtBenchError("CUDA is not available in torch.")

    input_name = "input"
    output_name = "output"
    if engine.get_tensor_mode(input_name) != trt.TensorIOMode.INPUT:
        raise TrtBenchError("Engine input tensor name mismatch.")
    if engine.get_tensor_mode(output_name) != trt.TensorIOMode.OUTPUT:
        raise TrtBenchError("Engine output tensor name mismatch.")

    def _torch_dtype(t: Any) -> torch.dtype:
        if t == trt.DataType.HALF:
            return torch.float16
        if t == trt.DataType.FLOAT:
            return torch.float32
        if t == trt.DataType.INT8:
            return torch.int8
        if t == trt.DataType.INT32:
            return torch.int32
        raise TrtBenchError(f"Unsupported TensorRT dtype: {t}")

    inp_dtype = _torch_dtype(engine.get_tensor_dtype(input_name))
    out_dtype = _torch_dtype(engine.get_tensor_dtype(output_name))

    context = engine.create_execution_context(trt.ExecutionContextAllocationStrategy.STATIC)
    if context is None:
        raise TrtBenchError("Failed to create execution context.")
    context.set_input_shape(input_name, input_shape)
    out_shape = tuple(int(x) for x in context.get_tensor_shape(output_name))
    if any(x <= 0 for x in out_shape):
        raise TrtBenchError(f"Invalid output shape: {out_shape}")

    d_in = torch.empty(input_shape, dtype=inp_dtype, device="cuda")
    d_out = torch.empty(out_shape, dtype=out_dtype, device="cuda")

    stream = torch.cuda.Stream()
    context.set_tensor_address(input_name, int(d_in.data_ptr()))
    context.set_tensor_address(output_name, int(d_out.data_ptr()))

    with torch.cuda.stream(stream):
        for _ in range(int(warmup_iters)):
            ok = context.execute_async_v3(stream.cuda_stream)
            if not ok:
                raise TrtBenchError("execute_async_v3 failed during warmup.")
        stream.synchronize()

        times: list[float] = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(int(measure_iters)):
            start.record(stream)
            ok = context.execute_async_v3(stream.cuda_stream)
            if not ok:
                raise TrtBenchError("execute_async_v3 failed during measure.")
            end.record(stream)
            end.synchronize()
            times.append(float(start.elapsed_time(end)))

    arr = np.array(times, dtype=np.float32)
    return {
        "latency_ms_mean": float(arr.mean()),
        "latency_ms_p50": float(np.percentile(arr, 50)),
        "latency_ms_p90": float(np.percentile(arr, 90)),
        "latency_ms_std": float(arr.std()),
    }


def bench_block(
    *,
    kind: str,
    cin: int,
    cout: int,
    h: int,
    w: int,
    k: int,
    stride: int,
    exp: int,
    se: int,
    cfg: TrtBenchConfig,
) -> dict[str, Any]:
    trt = _trt()
    if kind == "conv":
        engine = _build_engine_conv(cin=cin, cout=cout, h=h, w=w, k=k, stride=stride, cfg=cfg)
    elif kind == "mbconv":
        engine = _build_engine_mbconv(cin=cin, cout=cout, h=h, w=w, k=k, stride=stride, exp=exp, se=se, cfg=cfg)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    stats = bench_engine(engine, input_shape=(1, int(cin), int(h), int(w)), warmup_iters=cfg.warmup_iters, measure_iters=cfg.measure_iters)
    return {
        **stats,
        "gpu": get_gpu_name(),
        "trt_version": trt.__version__,
    }
