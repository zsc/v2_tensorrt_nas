# v2_tensorrt_nas

Hardware-aware NAS on NVIDIA GPU (TensorRT latency) for **SVHN / CIFAR-10 / CIFAR-100**.

This repo is intentionally engineering-first: SPOS-style **single-path supernet** training, then **multi-objective evolutionary search** with a **TensorRT latency oracle** (LUT + optional regressor).

## Quickstart

### 1) Install deps

This environment already needs CUDA/Torch/TensorRT. For configs, install PyYAML:

```bash
pip install pyyaml
```

### 2) Train supernet (smoke run)

```bash
python -m nas.train_supernet --config configs/supernet_smoke.yaml
```

Artifacts go to `outputs/`.

### 3) (Optional) Build latency LUT + train predictor

```bash
python -m nas.latency.build_lut --config configs/latency_smoke.yaml
python -m nas.latency.train_predictor --config configs/latency_smoke.yaml
```

### 4) Run evolutionary search (smoke run)

```bash
python -m nas.search.evo --config configs/search_smoke.yaml --time_budget_hours 0.05
```

### 5) Finalize a candidate (train from scratch + export + TensorRT measure)

```bash
python -m nas.finalize --config configs/finalize_smoke.yaml
```

## Docs

- `ast.md`: architecture AST / encoding spec used by the implementation.

