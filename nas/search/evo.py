from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any
from typing import Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from nas.export.onnx_export import export_onnx_classification
from nas.export.trt_build import TrtBuildError, build_engine_from_onnx
from nas.export.trt_measure import TrtMeasureError, measure_engine_file
from nas.latency.oracle import LatencyOracle
from nas.latency.lut_store import LutRow, append_rows_csv
from nas.search.evaluate import L0EvalConfig, evaluate_l0
from nas.search.nsga2 import assign_rank_and_crowding
from nas.latency.train_predictor import train_predictor
from nas.models.fixed import FixedSubnet
from nas.spaces.cifar_space import CifarSearchSpace, OP_IDS_ALL, OP_IDS_NO_SKIP
from nas.spaces.encoding import (
    ArchEncoding,
    BlockToken,
    encoding_from_dict,
    MacroSpec,
    StageWidthToken,
    encoding_to_dict,
    save_encoding_json,
)
from nas.train.dataloaders import build_dataloaders
from nas.train.supernet_trainer import load_supernet_checkpoint
from nas.utils.config import get, load_config, resolve_run_paths
from nas.utils.logging import JsonlLogger, log_kv
from nas.utils.seed import set_seed

_DATASET_IDS: tuple[str, ...] = ("svhn", "cifar10", "cifar100")


@dataclass(frozen=True)
class L1EvalConfig:
    enabled: bool = False
    top_k: int = 0
    interval: int = 1
    updates: int = 0
    bn_calib_batches: int = 2
    val_batches: int = 4
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0005
    train_scope: str = "heads"
    target_seconds: float = 0.0


@dataclass(frozen=True)
class PredictorRefreshConfig:
    enabled: bool = False
    interval_generations: int = 1
    min_l2_points: int = 2
    min_lut_rows: int = 20
    predictor_lr: float | None = None
    predictor_epochs: int | None = None
    test_ratio: float = 0.2


@dataclass(frozen=True)
class SelectionConfig:
    top_k_candidates: int = 20
    latency_budget_ms: float | None = None
    fastest_acc_ratio: float = 0.95
    fastest_acc_min: float = 0.0


@dataclass(frozen=True)
class L2EvalConfig:
    enabled: bool = False
    top_k: int = 0
    interval: int = 1
    fp16: bool = True
    workspace_mb: int = 1024
    warmup_iters: int = 200
    measure_iters: int = 1000
    dataset_id: str = "cifar100"
    trt_measurements_per_arch: int = 1


def _macro_from_cfg(cfg: dict[str, Any]) -> MacroSpec:
    space = cfg["space"]
    return MacroSpec(
        stem_out=int(space["stem_out"]),
        stage_blocks=tuple(int(x) for x in space["stage_blocks"]),
        stage_base_channels=tuple(int(x) for x in space["stage_base_channels"]),
        stage_downsample=tuple(bool(x) for x in space["stage_downsample"]),
        width_multipliers=tuple(float(x) for x in space.get("width_multipliers", (1.0, 1.25, 1.5, 2.0))),
    )


def _encoding_signature(enc: ArchEncoding) -> str:
    widths = tuple((w.stage_index, float(w.width_mult), int(w.out_channels)) for w in enc.stage_widths)
    blocks = tuple((t.stage_index, t.block_index, int(t.op_id), int(t.se)) for t in enc.blocks)
    return str((widths, blocks))


def _dedup_archs(archs: list[ArchEncoding]) -> list[ArchEncoding]:
    out: list[ArchEncoding] = []
    seen: set[str] = set()
    for a in archs:
        sig = _encoding_signature(a)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(a)
    return out


def _l1_candidate_indices(
    scores: list[dict[str, float]],
    top_k: int,
) -> list[int]:
    if top_k <= 0:
        return []
    k = min(top_k, len(scores))
    idxs = sorted(range(len(scores)), key=lambda i: (-float(scores[i]["acc_mean"]), float(scores[i]["latency_pred_ms"])))
    return idxs[:k]


def _l2_cache_key(enc: ArchEncoding) -> str:
    return hashlib.sha256(_encoding_signature(enc).encode("utf-8")).hexdigest()


def _top_k_indices(
    scores: list[dict[str, float]],
    top_k: int,
) -> list[int]:
    if top_k <= 0:
        return []
    k = min(top_k, len(scores))
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]["acc_mean"]), float(scores[i]["latency_pred_ms"])))[:k]


def _rng_state_to_json(state: Any) -> Any:
    if isinstance(state, tuple):
        return [_rng_state_to_json(x) for x in state]
    if isinstance(state, list):
        return [_rng_state_to_json(x) for x in state]
    return state


def _rng_state_from_json(state: Any) -> Any:
    if isinstance(state, list):
        return tuple(_rng_state_from_json(x) for x in state)
    return state


def _state_path(run_dir: Path) -> Path:
    return run_dir / "search_state.json"


def _metric_or_default(metrics: dict[str, Any], key: str, default: float) -> float:
    value = metrics.get(key, default)
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _objectives(metrics: dict[str, float]) -> list[float]:
    acc_mean = _metric_or_default(metrics, "acc_mean", 0.0)
    acc_min = _metric_or_default(metrics, "acc_min", 0.0)
    lat = _metric_or_default(metrics, "latency_pred_ms", float("inf"))
    return [-acc_mean, -acc_min, lat]


def _evaluate_one_l1(
    *,
    enc: ArchEncoding,
    model: torch.nn.Module,
    loaders: dict[str, Any],
    device: torch.device,
    l0_metrics: dict[str, float],
    cfg: L1EvalConfig,
) -> dict[str, float]:
    if cfg.updates <= 0 and cfg.target_seconds <= 0:
        out = dict(l0_metrics)
        out["acc_source"] = out.get("acc_source", "l0")
        return out

    worker = copy.deepcopy(model).to(device)
    worker.eval()

    if cfg.train_scope == "all":
        for p in worker.parameters():
            p.requires_grad = True
    else:
        for name, p in worker.named_parameters():
            p.requires_grad = name.startswith("heads.")

    opt_params = [p for p in worker.parameters() if p.requires_grad]
    if not opt_params:
        out = dict(l0_metrics)
        out["acc_source"] = out.get("acc_source", "l0")
        return out

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(opt_params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)

    iters: dict[str, Iterator[tuple[torch.Tensor, torch.Tensor]]] = {
        ds: iter(loaders[ds].train) for ds in _DATASET_IDS
    }
    max_steps = int(cfg.updates)
    max_steps = max(0, max_steps)
    max_seconds = float(cfg.target_seconds)
    start_ts = time.perf_counter()
    step = 0
    while True:
        if max_steps > 0 and step >= max_steps:
            break
        if max_seconds > 0 and (time.perf_counter() - start_ts) >= max_seconds:
            break
        step += 1
        ds = _DATASET_IDS[step % len(_DATASET_IDS)]
        batch_it = iters[ds]
        try:
            images, targets = next(batch_it)
        except StopIteration:
            batch_it = iter(loaders[ds].train)
            iters[ds] = batch_it
            images, targets = next(batch_it)

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = worker.forward_logits(images, dataset_id=ds, enc=enc)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
    out = dict(l0_metrics)
    if step == 0:
        out["acc_source"] = out.get("acc_source", "l0")
        out["l1_steps"] = 0
        out["l1_seconds"] = float(time.perf_counter() - start_ts)
        return out

    l1_metrics = evaluate_l0(
        model=worker,
        enc=enc,
        loaders=loaders,
        device=device,
        cfg=L0EvalConfig(
            bn_calib_batches=cfg.bn_calib_batches,
            val_batches=cfg.val_batches,
        ),
    )
    out = dict(l0_metrics)
    out.update(l1_metrics)
    out["latency_pred_ms"] = float(l0_metrics["latency_pred_ms"])
    out["acc_source"] = "l1"
    out["acc_mean_l0"] = float(l0_metrics["acc_mean"])
    out["acc_min_l0"] = float(l0_metrics["acc_min"])
    out["acc_mean_l1"] = float(l1_metrics["acc_mean"])
    out["acc_min_l1"] = float(l1_metrics["acc_min"])
    out["l1_steps"] = int(step)
    out["l1_seconds"] = float(time.perf_counter() - start_ts)
    return out


def _append_measured_architecture_lut(
    *,
    oracle: LatencyOracle,
    enc: ArchEncoding,
    latency_ms: float,
    latency_ms_p50: float,
    latency_ms_p90: float,
    latency_ms_std: float,
    sample_count: int,
    lut_csv: str | None,
    context: str,
) -> None:
    if lut_csv is None:
        return
    specs = oracle.iter_block_ms_specs(enc)
    if not specs:
        return

    baseline = [float(ms) for *_, ms in specs]
    total_pred = sum(baseline)
    n_blocks = len(specs)
    if total_pred <= 0:
        block_weights = [1.0 / max(1, n_blocks)] * n_blocks
    else:
        block_weights = [value / total_pred for value in baseline]

    arch_id = _l2_cache_key(enc)
    rows: list[LutRow] = []
    for idx, (spec, weight) in enumerate(zip(specs, block_weights)):
        kind, op_id, cin, cout, h, w, k, stride, exp, se, _ = spec
        block_mean = float(latency_ms * weight)
        block_p50 = float(latency_ms_p50 * weight)
        block_p90 = float(latency_ms_p90 * weight)
        block_std = float(latency_ms_std * weight)
        rows.append(
            LutRow(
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
                dtype=str(oracle.dtype),
                latency_ms_mean=block_mean,
                latency_ms_p50=block_p50,
                latency_ms_p90=block_p90,
                latency_ms_std=block_std,
                sample_count=sample_count,
                gpu="",
                trt_version="",
                context=f"{context}|arch={arch_id}|block={idx}",
                sample_id=f"{arch_id}|block={idx}",
            )
        )

    append_rows_csv(lut_csv, rows, deduplicate=True)


def _evaluate_one_l2(
    *,
    enc: ArchEncoding,
    space: CifarSearchSpace,
    run_dir: Path,
    oracle: LatencyOracle,
    lut_csv: str | None,
    l2_context: str,
    cfg: L2EvalConfig,
    l0_metrics: dict[str, float],
    dataset_id: str,
) -> tuple[dict[str, float], float | None]:
    if not cfg.enabled or cfg.top_k <= 0 or cfg.trt_measurements_per_arch <= 0:
        return dict(l0_metrics), None

    arch = space.decode(enc)
    model = FixedSubnet(arch=arch, dataset_id=dataset_id)
    model.eval()

    l2_cache = run_dir / "l2_cache"
    l2_cache.mkdir(parents=True, exist_ok=True)
    stem = _l2_cache_key(enc)
    onnx_path = l2_cache / f"{stem}.onnx"
    engine_path = l2_cache / f"{stem}.engine"

    try:
        if not onnx_path.exists():
            export_onnx_classification(model=model.cpu(), onnx_path=onnx_path)
        build_engine_from_onnx(
            onnx_path=onnx_path,
            engine_path=engine_path,
            fp16=cfg.fp16,
            workspace_mb=cfg.workspace_mb,
        )
    except (TrtBuildError, TrtMeasureError, RuntimeError, OSError, ValueError) as exc:
        out = dict(l0_metrics)
        out["latency_source"] = "l2_fail"
        out["l2_error"] = str(exc)
        out["trt_measurements"] = 0
        return out, None

    measured_vals: list[float] = []
    p50_vals: list[float] = []
    p90_vals: list[float] = []
    std_vals: list[float] = []

    for _ in range(max(1, cfg.trt_measurements_per_arch)):
        try:
            lat = measure_engine_file(
                engine_path=engine_path,
                warmup_iters=cfg.warmup_iters,
                measure_iters=cfg.measure_iters,
            )
        except (TrtMeasureError, RuntimeError, OSError, ValueError) as exc:
            out = dict(l0_metrics)
            out["latency_source"] = "l2_fail"
            out["l2_error"] = str(exc)
            out["trt_measurements"] = 0
            return out, None
        measured_vals.append(float(lat["latency_ms_mean"]))
        p50_vals.append(float(lat["latency_ms_p50"]))
        p90_vals.append(float(lat["latency_ms_p90"]))
        std_vals.append(float(lat.get("latency_ms_std", 0.0)))

    measured = float(sum(measured_vals) / len(measured_vals))
    measured_std = float(np.mean(std_vals)) if std_vals else 0.0
    out = dict(l0_metrics)
    out["latency_pred_ms"] = measured
    out["latency_ms_mean"] = measured
    out["latency_ms_p50"] = float(sum(p50_vals) / len(p50_vals))
    out["latency_ms_p90"] = float(sum(p90_vals) / len(p90_vals))
    out["latency_ms_std"] = measured_std
    out["latency_source"] = "trt"
    out["trt_measurements"] = len(measured_vals)
    out["acc_source"] = l0_metrics.get("acc_source", "l0")
    oracle.register_arch_latency(enc=enc, latency_ms=measured)
    _append_measured_architecture_lut(
        oracle=oracle,
        enc=enc,
        latency_ms=measured,
        latency_ms_p50=float(sum(p50_vals) / len(p50_vals)),
        latency_ms_p90=float(sum(p90_vals) / len(p90_vals)),
        latency_ms_std=measured_std,
        sample_count=len(measured_vals),
        lut_csv=lut_csv,
        context=l2_context,
    )
    return out, measured


def _valid_ops_for_position(*, space: CifarSearchSpace, enc: ArchEncoding, stage_index: int, block_index: int) -> tuple[int, ...]:
    stride = 2 if (space.macro.stage_downsample[stage_index] and block_index == 0) else 1
    if stage_index == 0 and block_index == 0:
        cin = int(space.macro.stem_out)
    elif block_index == 0:
        cin = int(enc.stage_widths[stage_index - 1].out_channels)
    else:
        cin = int(enc.stage_widths[stage_index].out_channels)
    cout = int(enc.stage_widths[stage_index].out_channels)
    if stride == 1 and cin == cout:
        return OP_IDS_ALL
    return OP_IDS_NO_SKIP


def _mutate_encoding(
    base: ArchEncoding,
    rng: random.Random,
    space: CifarSearchSpace,
    mutation_rate: float,
) -> ArchEncoding:
    stage_widths = [
        StageWidthToken(stage_index=tok.stage_index, width_mult=tok.width_mult, out_channels=tok.out_channels)
        for tok in base.stage_widths
    ]
    blocks = [
        BlockToken(stage_index=tok.stage_index, block_index=tok.block_index, op_id=tok.op_id, se=tok.se)
        for tok in base.blocks
    ]

    for idx, tok in enumerate(stage_widths):
        if rng.random() < mutation_rate:
            width_choices = [x for x in space.macro.width_multipliers if abs(float(x) - float(tok.width_mult)) > 1e-12]
            if width_choices:
                mult = float(rng.choice(width_choices))
                stage_widths[idx] = StageWidthToken(
                    stage_index=tok.stage_index,
                    width_mult=mult,
                    out_channels=space.macro.stage_out_channels(tok.stage_index, mult),
                )

    mut = ArchEncoding(version=base.version, macro=base.macro, stage_widths=tuple(stage_widths), blocks=tuple(blocks))

    for idx, tok in enumerate(blocks):
        if rng.random() >= mutation_rate:
            continue
        valid = _valid_ops_for_position(space=space, enc=mut, stage_index=tok.stage_index, block_index=tok.block_index)
        if len(valid) == 0:
            continue
        cand = int(rng.choice(list(valid)))
        if cand == tok.op_id:
            if rng.random() < 0.5 and len(valid) > 1:
                cand = int(rng.choice([x for x in valid if int(x) != tok.op_id]))
        se = tok.se
        if cand >= 3:
            if rng.random() < 0.5:
                se = 1 - int(se)
            else:
                se = int(rng.random() < 0.5)
        else:
            se = 0
        blocks[idx] = BlockToken(
            stage_index=tok.stage_index,
            block_index=tok.block_index,
            op_id=cand,
            se=se,
        )

    return space.repair(ArchEncoding(version=base.version, macro=base.macro, stage_widths=tuple(stage_widths), blocks=tuple(blocks)), rng=rng)


def _crossover(
    parent_a: ArchEncoding,
    parent_b: ArchEncoding,
    rng: random.Random,
    crossover_rate: float,
    space: CifarSearchSpace,
) -> ArchEncoding:
    if rng.random() > crossover_rate:
        return parent_a

    widths = list(parent_a.stage_widths)
    if len(widths) > 1:
        cut = rng.randrange(1, len(widths))
        for i in range(cut, len(widths)):
            widths[i] = parent_b.stage_widths[i]

    blocks = list(parent_a.blocks)
    if len(blocks) > 1:
        cut_b = rng.randrange(1, len(blocks))
        for i in range(cut_b, len(blocks)):
            blocks[i] = parent_b.blocks[i]

    return space.repair(
        ArchEncoding(
            version=parent_a.version,
            macro=parent_a.macro,
            stage_widths=tuple(widths),
            blocks=tuple(blocks),
        ),
        rng=rng,
    )


def _select_parent(
    rng: random.Random,
    ranks: dict[int, int],
    crowding: dict[int, float],
    n: int,
) -> int:
    a = rng.randrange(n)
    b = rng.randrange(n)
    ra = ranks[a]
    rb = ranks[b]
    if ra < rb:
        return a
    if rb < ra:
        return b
    return a if crowding.get(a, 0.0) > crowding.get(b, 0.0) else b


def _evaluate_one(
    *,
    enc: ArchEncoding,
    model: torch.nn.Module,
    loaders: dict[str, Any],
    oracle: LatencyOracle,
    device: torch.device,
    cfg: L0EvalConfig,
    cache: dict[str, dict[str, float]],
) -> dict[str, float]:
    sig = _encoding_signature(enc)
    if sig in cache:
        return cache[sig]

    metrics = evaluate_l0(model=model, enc=enc, loaders=loaders, device=device, cfg=cfg)
    latency_ms, latency_meta = oracle.predict_encoding_ms_with_meta(enc)
    metrics["latency_pred_ms"] = float(latency_ms)
    metrics["latency_block_count"] = latency_meta.block_count
    metrics["latency_block_noisy_count"] = latency_meta.blocks_noisy
    metrics["latency_block_noisy_fraction"] = float(latency_meta.noisy_block_fraction)
    metrics["latency_block_noise_max"] = float(latency_meta.max_block_noise_ratio)
    metrics["latency_block_noise_mean"] = float(latency_meta.mean_block_noise_ratio)
    metrics["latency_block_warn_rows"] = int(latency_meta.warn_rows)
    metrics["latency_block_reject_rows"] = int(latency_meta.reject_rows)
    metrics["latency_lut_fallback_rows"] = latency_meta.fallback_rows
    metrics["latency_has_noisy_rows"] = bool(latency_meta.has_noisy)
    metrics["latency_has_std_missing"] = bool(latency_meta.has_std_missing)
    if latency_meta.warn_rows > 0 or latency_meta.reject_rows > 0:
        log_kv(
            event="latency_noise_alert",
            arch_signature=sig,
            warn_rows=int(latency_meta.warn_rows),
            reject_rows=int(latency_meta.reject_rows),
            max_noise_ratio=float(latency_meta.max_block_noise_ratio),
            warn_threshold=float(latency_meta.warn_threshold),
            reject_threshold=float(latency_meta.reject_threshold),
            fallback_rows=int(latency_meta.fallback_rows),
        )
    cache[sig] = metrics
    return metrics


def _update_pareto_log(
    *,
    pareto_front_logger: JsonlLogger,
    population: list[ArchEncoding],
    scores: list[dict[str, float]],
    objective_values: list[list[float]],
) -> list[int]:
    ranks = assign_rank_and_crowding(objective_values)
    fronts = [idx for idx, r in ranks.rank.items() if r == 0]
    for idx in fronts:
        pareto_front_logger.write(
            {
                "arch": encoding_to_dict(population[idx]),
                **scores[idx],
                "objectives": {
                    "acc_mean": -objective_values[idx][0],
                    "acc_min": -objective_values[idx][1],
                    "latency_ms": objective_values[idx][2],
                },
            }
    )
    return fronts


def _refresh_predictor(
    *,
    oracle: LatencyOracle,
    cfg: PredictorRefreshConfig,
    lut_csv: str | None,
    predictor_pt: str | None,
    rng: random.Random,
    device: torch.device,
    generation: int,
) -> None:
    if not cfg.enabled or predictor_pt is None or lut_csv is None:
        return
    if not Path(lut_csv).exists():
        return
    try:
        rows_count = len(Path(lut_csv).read_text(encoding="utf-8").splitlines()) - 1
    except Exception:
        rows_count = 0
    if rows_count < max(1, cfg.min_lut_rows):
        return
    try:
        train_predictor(
            lut_csv=lut_csv,
            predictor_pt=predictor_pt,
            rng=rng,
            device=device,
            predictor_lr=float(cfg.predictor_lr) if cfg.predictor_lr is not None else 1e-2,
            predictor_epochs=int(cfg.predictor_epochs) if cfg.predictor_epochs is not None else 300,
            min_rows=max(1, cfg.min_lut_rows),
            test_ratio=float(cfg.test_ratio),
            log=True,
        )
    except Exception as exc:
        log_kv(event="predictor_refresh_failed", generation=generation, error=str(exc))
        return

    oracle.reload_predictor(predictor_pt=predictor_pt, device=device)
    log_kv(event="predictor_refreshed", generation=generation, predictor_pt=predictor_pt, rows_count=rows_count)


def _metrics_preferred(
    *,
    sig: str,
    cache_l0: dict[str, dict[str, float]],
    cache_l1: dict[str, dict[str, float]],
    cache_l2: dict[str, dict[str, float]],
) -> dict[str, float] | None:
    if sig in cache_l2:
        return cache_l2[sig]
    if sig in cache_l1:
        return cache_l1[sig]
    return cache_l0.get(sig)


def _build_selection(
    *,
    seen_archs: dict[str, ArchEncoding],
    cache_l0: dict[str, dict[str, float]],
    cache_l1: dict[str, dict[str, float]],
    cache_l2: dict[str, dict[str, float]],
    cfg: SelectionConfig,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    for sig, enc in seen_archs.items():
        metrics = _metrics_preferred(sig=sig, cache_l0=cache_l0, cache_l1=cache_l1, cache_l2=cache_l2)
        if metrics is None:
            continue
        try:
            objectives = _objectives(metrics)
        except Exception:
            continue
        candidates.append(
            {
                "sig": sig,
                "arch": encoding_to_dict(enc),
                "metrics": dict(metrics),
                "objectives": {
                    "acc_mean": -objectives[0],
                    "acc_min": -objectives[1],
                    "latency_ms": objectives[2],
                },
            }
        )

    candidates.sort(key=lambda item: (-item["objectives"]["acc_mean"], item["objectives"]["latency_ms"]))
    top_k = max(0, cfg.top_k_candidates)
    top = candidates[:top_k] if top_k > 0 else []

    if not candidates:
        return [], {}

    best_acc_mean = candidates[0]["objectives"]["acc_mean"]
    acc_floor = float(cfg.fastest_acc_min)
    if acc_floor <= 0.0:
        acc_floor = best_acc_mean * float(cfg.fastest_acc_ratio)
    if cfg.latency_budget_ms is not None and cfg.latency_budget_ms > 0:
        balanced = max((c for c in candidates if c["objectives"]["latency_ms"] <= cfg.latency_budget_ms), key=lambda c: c["objectives"]["acc_mean"], default=None)
    else:
        balanced = candidates[0]
    fastest = None
    filtered_fastest = [c for c in candidates if c["objectives"]["acc_mean"] >= acc_floor]
    if filtered_fastest:
        fastest = min(filtered_fastest, key=lambda c: c["objectives"]["latency_ms"])
    else:
        fastest = min(candidates, key=lambda c: c["objectives"]["latency_ms"])
    best_acc = candidates[0]

    return top, {
        "balanced": balanced,
        "fastest": fastest,
        "best_acc": best_acc,
        "best": best_acc,
    }


def _save_search_state(
    *,
    run_dir: Path,
    generation: int,
    seed: int,
    macro: MacroSpec,
    population: list[ArchEncoding],
    scores: list[dict[str, float]],
    cache_l0: dict[str, dict[str, float]],
    cache_l1: dict[str, dict[str, float]],
    cache_l2: dict[str, dict[str, float]],
    rng: random.Random,
    eval_count: int,
    oracle: LatencyOracle,
) -> None:
    payload = {
        "schema": "evo_search_state_v1",
        "generation": generation,
        "seed": int(seed),
        "macro": {
            "stem_out": macro.stem_out,
            "stage_blocks": list(macro.stage_blocks),
            "stage_base_channels": list(macro.stage_base_channels),
            "stage_downsample": list(macro.stage_downsample),
            "width_multipliers": list(macro.width_multipliers),
        },
        "population": [encoding_to_dict(enc) for enc in population],
        "scores": scores,
        "cache_l0": cache_l0,
        "cache_l1": cache_l1,
        "cache_l2": cache_l2,
        "l1": len(cache_l1),
        "l2": len(cache_l2),
        "rng_state": _rng_state_to_json(rng.getstate()),
        "eval_count": int(eval_count),
        "oracle": {"measured_latency": dict(oracle.get_measured_latencies())},
    }
    with _state_path(run_dir).open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _load_search_state(run_dir: Path) -> dict[str, Any] | None:
    state_file = _state_path(run_dir)
    if not state_file.exists():
        return None
    try:
        with state_file.open("r", encoding="utf-8") as f:
            state = json.load(f)
    except Exception:
        return None
    if not isinstance(state, dict):
        return None
    if state.get("schema") != "evo_search_state_v1":
        return None
    if not isinstance(state.get("population"), list) or not isinstance(state.get("scores"), list):
        return None
    return state


def _state_macro_to_macro(state_macro: Any) -> MacroSpec:
    if not isinstance(state_macro, dict):
        raise ValueError("Invalid state macro.")
    return MacroSpec(
        stem_out=int(state_macro["stem_out"]),
        stage_blocks=tuple(int(x) for x in state_macro["stage_blocks"]),
        stage_base_channels=tuple(int(x) for x in state_macro["stage_base_channels"]),
        stage_downsample=tuple(bool(x) for x in state_macro["stage_downsample"]),
        width_multipliers=tuple(float(x) for x in state_macro.get("width_multipliers", (1.0, 1.25, 1.5, 2.0))),
    )


def _run_search(cfg: dict[str, Any]) -> tuple[ArchEncoding, dict[str, float], int]:
    seed = int(get(cfg, "seed", 0))
    set_seed(seed)
    rng = random.Random(seed)

    run_paths = resolve_run_paths(cfg)
    device = torch.device(str(get(cfg, "device", "cuda" if torch.cuda.is_available() else "cpu")))

    search_cfg = cfg["search"]
    pop_size = int(search_cfg.get("population_size", 16))
    offspring_size = int(search_cfg.get("offspring_size", pop_size))
    mutation_rate = float(search_cfg.get("mutation_rate", 0.2))
    crossover_rate = float(search_cfg.get("crossover_rate", 0.5))
    bn_calib_batches = int(search_cfg.get("bn_calib_batches", 2))
    val_batches = int(search_cfg.get("val_batches", 2))
    max_generations = int(search_cfg.get("max_generations", 20))
    log_every = int(search_cfg.get("log_every", 1))
    l1_cfg_raw = search_cfg.get("l1", {})
    if not isinstance(l1_cfg_raw, dict):
        l1_cfg_raw = {}
    l1_cfg = L1EvalConfig(
        enabled=bool(l1_cfg_raw.get("enabled", False)),
        top_k=max(0, int(l1_cfg_raw.get("top_k", 0))),
        interval=max(1, int(l1_cfg_raw.get("interval", 1))),
        updates=int(l1_cfg_raw.get("updates", 0)),
        bn_calib_batches=int(l1_cfg_raw.get("bn_calib_batches", 2)),
        val_batches=int(l1_cfg_raw.get("val_batches", 4)),
        lr=float(l1_cfg_raw.get("lr", 0.01)),
        momentum=float(l1_cfg_raw.get("momentum", 0.9)),
        weight_decay=float(l1_cfg_raw.get("weight_decay", 0.0005)),
        train_scope=str(l1_cfg_raw.get("train_scope", "heads")).lower(),
        target_seconds=float(l1_cfg_raw.get("target_seconds", 0.0)),
    )
    if l1_cfg.train_scope not in {"heads", "all"}:
        l1_cfg = L1EvalConfig(
            **{**l1_cfg.__dict__, "train_scope": "heads"},
        )
    predictor_refresh_raw = search_cfg.get("predictor_refresh", {})
    if not isinstance(predictor_refresh_raw, dict):
        predictor_refresh_raw = {}
    predictor_refresh = PredictorRefreshConfig(
        enabled=bool(predictor_refresh_raw.get("enabled", False)),
        interval_generations=max(1, int(predictor_refresh_raw.get("interval_generations", 1))),
        min_l2_points=max(1, int(predictor_refresh_raw.get("min_l2_points", 2))),
        min_lut_rows=max(20, int(predictor_refresh_raw.get("min_lut_rows", 20))),
        predictor_lr=(
            float(predictor_refresh_raw["predictor_lr"])
            if predictor_refresh_raw.get("predictor_lr") is not None
            else None
        ),
        predictor_epochs=(
            int(predictor_refresh_raw.get("predictor_epochs"))
            if predictor_refresh_raw.get("predictor_epochs") is not None
            else None
        ),
        test_ratio=float(predictor_refresh_raw.get("test_ratio", 0.2)),
    )
    selection_raw = search_cfg.get("selection", {})
    if not isinstance(selection_raw, dict):
        selection_raw = {}
    selection_cfg = SelectionConfig(
        top_k_candidates=max(0, int(selection_raw.get("top_k_candidates", 20))),
        latency_budget_ms=(
            None
            if selection_raw.get("latency_budget_ms") is None
            else float(selection_raw.get("latency_budget_ms"))
        ),
        fastest_acc_ratio=float(selection_raw.get("fastest_acc_ratio", 0.95)),
        fastest_acc_min=float(selection_raw.get("fastest_acc_min", 0.0)),
    )
    l2_cfg_raw = search_cfg.get("l2", {})
    if not isinstance(l2_cfg_raw, dict):
        l2_cfg_raw = {}
    l2_cfg = L2EvalConfig(
        enabled=bool(l2_cfg_raw.get("enabled", False)),
        top_k=max(0, int(l2_cfg_raw.get("top_k", 0))),
        interval=max(1, int(l2_cfg_raw.get("interval", 1))),
        fp16=bool(l2_cfg_raw.get("fp16", True)),
        workspace_mb=int(l2_cfg_raw.get("workspace_mb", 1024)),
        warmup_iters=int(l2_cfg_raw.get("warmup_iters", 200)),
        measure_iters=int(l2_cfg_raw.get("measure_iters", 1000)),
        dataset_id=str(l2_cfg_raw.get("dataset_id", "cifar100")),
        trt_measurements_per_arch=max(1, int(l2_cfg_raw.get("trt_measurements_per_arch", 1))),
    )
    l2_dataset_id = l2_cfg.dataset_id
    if l2_dataset_id not in _DATASET_IDS:
        l2_dataset_id = "cifar100"

    data_cfg = cfg["data"]
    loaders = build_dataloaders(
        root=str(data_cfg.get("root", "data")),
        use_fake=bool(data_cfg.get("use_fake", False)),
        batch_size=int(data_cfg.get("batch_size", 128)),
        num_workers=int(data_cfg.get("num_workers", 2)),
        val_fraction=float(data_cfg.get("val_fraction", 0.1)),
        seed=seed,
    )

    ckpt = get(cfg, "supernet.checkpoint", None)
    if ckpt is None:
        raise ValueError("Missing supernet.checkpoint in config")
    model = load_supernet_checkpoint(ckpt, device=device)

    macro = _macro_from_cfg(cfg)
    space = CifarSearchSpace(macro=macro)

    lat_cfg = get(cfg, "latency", {})
    lut_csv = str(lat_cfg.get("lut_csv", str(run_paths.run_dir / "latency_lut.csv")))
    oracle_dtype = str(lat_cfg.get("dtype", "fp16"))
    oracle_context = (
        f"search|source=oracle|dtype={oracle_dtype}|fp16={l2_cfg.fp16}|ws={l2_cfg.workspace_mb}|"
        f"warmup={l2_cfg.warmup_iters}|measure={l2_cfg.measure_iters}|run={run_paths.run_dir.name}"
    )
    l2_context = (
        f"search_l2|fp16={l2_cfg.fp16}|ws={l2_cfg.workspace_mb}|"
        f"warmup={l2_cfg.warmup_iters}|measure={l2_cfg.measure_iters}|dataset={l2_dataset_id}|runs={run_paths.run_dir.name}"
    )
    oracle = LatencyOracle.from_files(
        macro=macro,
        lut_csv=lut_csv,
        predictor_pt=str(lat_cfg.get("predictor_pt", str(run_paths.run_dir / "latency_predictor.pt"))),
        device=device,
        dtype=oracle_dtype,
        context=oracle_context,
        context_weights=lat_cfg.get("context_weights"),
        context_match_threshold=float(lat_cfg.get("context_match_threshold", 0.7)),
        context_top_k=int(lat_cfg.get("context_top_k", 16)),
        warn_noise_ratio=float(lat_cfg.get("warn_noise_ratio", 0.12)),
        reject_noise_ratio=float(lat_cfg.get("reject_noise_ratio", 0.30)),
        noise_alpha=float(lat_cfg.get("noise_alpha", 1.2)),
    )

    jsonl = JsonlLogger(run_paths.run_dir / "evo_log.jsonl")
    pareto_log = JsonlLogger(run_paths.run_dir / "pareto_front.jsonl")
    time_budget_hours = float(search_cfg.get("time_budget_hours", float("inf")))
    budget_seconds = time_budget_hours * 3600.0
    start = time.time()

    eval_cfg = L0EvalConfig(bn_calib_batches=bn_calib_batches, val_batches=val_batches)
    cache_l0: dict[str, dict[str, float]] = {}
    cache_l1: dict[str, dict[str, float]] = {}
    cache_l2: dict[str, dict[str, float]] = {}
    predictor_refresh_wait = 0
    generation = 0
    eval_count = 0

    resume_enabled = bool(search_cfg.get("resume", False))
    start_generation = 1
    state = _load_search_state(run_paths.run_dir) if resume_enabled else None
    if state is not None:
        try:
            state_macro = _state_macro_to_macro(state.get("macro"))
            if state_macro != macro:
                raise ValueError
            population = [encoding_from_dict(x) for x in state["population"]]
            scores = [dict(v) for v in state["scores"]]
            cache_l0 = {str(k): dict(v) for k, v in state.get("cache_l0", {}).items()}
            cache_l1 = {str(k): dict(v) for k, v in state.get("cache_l1", {}).items()}
            cache_l2 = {str(k): dict(v) for k, v in state.get("cache_l2", {}).items()}
            measured = state.get("oracle", {}).get("measured_latency", {})
            if isinstance(measured, dict):
                oracle.set_measured_latencies({str(k): float(v) for k, v in measured.items() if isinstance(v, (int, float))})
            eval_count = int(state.get("eval_count", 0))
            start_generation = int(state.get("generation", 0)) + 1
            state_rng = state.get("rng_state")
            if state_rng is not None:
                rng.setstate(_rng_state_from_json(state_rng))
            log_kv(event="resume_search", path=str(_state_path(run_paths.run_dir)))
            if len(population) != len(scores):
                raise ValueError("State population and scores length mismatch.")
            population = _dedup_archs([space.repair(enc) for enc in population])
            if len(population) != len(scores):
                raise ValueError("State corrupted.")
        except Exception:
            population = [space.random_encoding(rng) for _ in range(pop_size)]
            population = _dedup_archs(population)
            while len(population) < pop_size:
                population.append(space.random_encoding(rng))
            scores = [
                _evaluate_one(
                    enc=enc,
                    model=model,
                    loaders=loaders,
                    oracle=oracle,
                    device=device,
                    cfg=eval_cfg,
                    cache=cache_l0,
                )
                for enc in population
            ]
            start_generation = 1
    else:
        population = [space.random_encoding(rng) for _ in range(pop_size)]
        population = _dedup_archs(population)
        while len(population) < pop_size:
            population.append(space.random_encoding(rng))

        scores = [
            _evaluate_one(enc=enc, model=model, loaders=loaders, oracle=oracle, device=device, cfg=eval_cfg, cache=cache_l0)
            for enc in population
        ]

    seen_archs: dict[str, ArchEncoding] = {_encoding_signature(enc): enc for enc in population}

    if l1_cfg.enabled and (l1_cfg.updates > 0 or l1_cfg.target_seconds > 0) and l1_cfg.top_k > 0 and start_generation == 1:
        l1_indices = _top_k_indices(scores, l1_cfg.top_k)
        for idx in l1_indices:
            sig = _encoding_signature(population[idx])
            if sig in cache_l1:
                scores[idx] = cache_l1[sig]
                continue
            metrics_l1 = _evaluate_one_l1(
                enc=population[idx],
                model=model,
                loaders=loaders,
                device=device,
                l0_metrics=scores[idx],
                cfg=l1_cfg,
            )
            cache_l1[sig] = metrics_l1
            scores[idx] = metrics_l1

    if l2_cfg.enabled and l2_cfg.top_k > 0 and start_generation == 1:
        l2_indices = _top_k_indices(scores, l2_cfg.top_k)
        for idx in l2_indices:
            sig = _encoding_signature(population[idx])
            if sig in cache_l2:
                scores[idx] = cache_l2[sig]
                if cache_l2[sig].get("latency_source") == "trt":
                    predictor_refresh_wait += 1
                continue
            metrics_l2, _ = _evaluate_one_l2(
                enc=population[idx],
                space=space,
                run_dir=run_paths.run_dir,
                oracle=oracle,
                lut_csv=lut_csv,
                l2_context=l2_context,
                cfg=l2_cfg,
                l0_metrics=scores[idx],
                dataset_id=l2_dataset_id,
            )
            cache_l2[sig] = metrics_l2
            scores[idx] = metrics_l2
            if metrics_l2.get("latency_source") == "trt":
                predictor_refresh_wait += 1

    if (
        predictor_refresh.enabled
        and predictor_refresh_wait >= predictor_refresh.min_l2_points
        and start_generation % max(1, predictor_refresh.interval_generations) == 0
    ):
        _refresh_predictor(
            oracle=oracle,
            cfg=predictor_refresh,
            lut_csv=lut_csv,
            predictor_pt=str(lat_cfg.get("predictor_pt", str(run_paths.run_dir / "latency_predictor.pt"))),
            rng=rng,
            device=device,
            generation=start_generation,
        )
        predictor_refresh_wait = 0

    objectives = [_objectives(m) for m in scores]
    ranks = assign_rank_and_crowding(objectives)
    front = _update_pareto_log(
        pareto_front_logger=pareto_log,
        population=population,
        scores=scores,
        objective_values=objectives,
    )

    eval_count = len(cache_l0) + len(cache_l1) + len(cache_l2)
    generation = start_generation - 1
    log_kv(
        generation=0,
        population=len(population),
        evaluations=eval_count,
        front=len(front),
        l1_candidates=sum(1 for s in scores if s.get("acc_source") == "l1"),
        l2_candidates=sum(1 for s in scores if s.get("latency_source") == "trt"),
    )
    jsonl.write({"generation": 0, "front_size": len(front), "evaluations": eval_count})

    if front:
        best_idx = front[0]
    else:
        best_idx = 0
    best_arch = population[best_idx]
    best_metrics = scores[best_idx]

    if start_generation <= 1:
        _save_search_state(
            run_dir=run_paths.run_dir,
            generation=generation,
            seed=seed,
            macro=macro,
            population=population,
            scores=scores,
            cache_l0=cache_l0,
            cache_l1=cache_l1,
            cache_l2=cache_l2,
            rng=rng,
            eval_count=eval_count,
            oracle=oracle,
        )

    for generation in range(start_generation, max_generations + 1):
        if time.time() - start > budget_seconds:
            break

        rank_dict = ranks.rank
        crowd_dict = ranks.crowding

        offspring: list[ArchEncoding] = []
        while len(offspring) < offspring_size:
            pa = _select_parent(rng, rank_dict, crowd_dict, n=len(population))
            pb = _select_parent(rng, rank_dict, crowd_dict, n=len(population))
            child = _crossover(population[pa], population[pb], rng, crossover_rate, space)
            child = _mutate_encoding(child, rng, space, mutation_rate)
            offspring.append(child)

        offspring = _dedup_archs(offspring)
        if len(offspring) < offspring_size:
            needed = offspring_size - len(offspring)
            for _ in range(needed):
                offspring.append(space.random_encoding(rng))

        all_pop = _dedup_archs(population + offspring)
        for enc in all_pop:
            seen_archs[_encoding_signature(enc)] = enc

        all_scores = [
            _evaluate_one(
                enc=enc,
                model=model,
                loaders=loaders,
                oracle=oracle,
                device=device,
                cfg=eval_cfg,
                cache=cache_l0,
            )
            for enc in all_pop
        ]

        all_scores_used = list(all_scores)
        for i, enc in enumerate(all_pop):
            sig = _encoding_signature(enc)
            if sig in cache_l2:
                all_scores_used[i] = cache_l2[sig]
                continue
            if sig in cache_l1:
                all_scores_used[i] = cache_l1[sig]

        if (
            l1_cfg.enabled
            and (l1_cfg.updates > 0 or l1_cfg.target_seconds > 0)
            and generation % l1_cfg.interval == 0
            and l1_cfg.top_k > 0
        ):
            l1_indices = _l1_candidate_indices(all_scores, l1_cfg.top_k)
            for idx in l1_indices:
                sig = _encoding_signature(all_pop[idx])
                if sig in cache_l1:
                    all_scores_used[idx] = cache_l1[sig]
                    continue
                metrics_l1 = _evaluate_one_l1(
                    enc=all_pop[idx],
                    model=model,
                    loaders=loaders,
                    device=device,
                    l0_metrics=all_scores[idx],
                    cfg=l1_cfg,
                )
                cache_l1[sig] = metrics_l1
                all_scores_used[idx] = metrics_l1

        if l2_cfg.enabled and l2_cfg.top_k > 0 and generation % l2_cfg.interval == 0:
            l2_indices = _top_k_indices(all_scores_used, l2_cfg.top_k)
            for idx in l2_indices:
                sig = _encoding_signature(all_pop[idx])
                if sig in cache_l2:
                    all_scores_used[idx] = cache_l2[sig]
                    if cache_l2[sig].get("latency_source") == "trt":
                        predictor_refresh_wait += 1
                    continue
                metrics_l2, _ = _evaluate_one_l2(
                    enc=all_pop[idx],
                    space=space,
                    run_dir=run_paths.run_dir,
                    oracle=oracle,
                    lut_csv=lut_csv,
                    l2_context=l2_context,
                    cfg=l2_cfg,
                    l0_metrics=all_scores_used[idx],
                    dataset_id=l2_dataset_id,
                )
                cache_l2[sig] = metrics_l2
                all_scores_used[idx] = metrics_l2
                if metrics_l2.get("latency_source") == "trt":
                    predictor_refresh_wait += 1

        if (
            predictor_refresh.enabled
            and predictor_refresh_wait >= predictor_refresh.min_l2_points
            and generation % max(1, predictor_refresh.interval_generations) == 0
        ):
            _refresh_predictor(
                oracle=oracle,
                cfg=predictor_refresh,
                lut_csv=lut_csv,
                predictor_pt=str(lat_cfg.get("predictor_pt", str(run_paths.run_dir / "latency_predictor.pt"))),
                rng=rng,
                device=device,
                generation=generation,
            )
            predictor_refresh_wait = 0

        all_objectives = [_objectives(m) for m in all_scores_used]
        ranks = assign_rank_and_crowding(all_objectives)

        sorted_idx = sorted(
            range(len(all_pop)),
            key=lambda i: (ranks.rank[i], -ranks.crowding.get(i, 0.0)),
        )

        selected_idx = sorted_idx[:pop_size]
        population = [all_pop[i] for i in selected_idx]
        scores = [all_scores_used[i] for i in selected_idx]
        objectives = [_objectives(s) for s in scores]
        ranks = assign_rank_and_crowding(objectives)

        front = [i for i, r in ranks.rank.items() if r == 0]

        pareto_log.write({"generation": generation, "front_size": len(front)})
        _update_pareto_log(
            pareto_front_logger=pareto_log,
            population=population,
            scores=scores,
            objective_values=objectives,
        )

        gen_best = max(range(len(population)), key=lambda i: (scores[i]["acc_mean"], -scores[i]["latency_pred_ms"]))
        if scores[gen_best]["acc_mean"] > best_metrics["acc_mean"]:
            best_arch = population[gen_best]
            best_metrics = scores[gen_best]

        eval_count = len(cache_l0) + len(cache_l1) + len(cache_l2)
        if generation % log_every == 0 or generation == 1:
            log_kv(
                generation=generation,
                best_acc_mean=float(best_metrics["acc_mean"]),
                best_acc_min=float(best_metrics["acc_min"]),
                best_latency=float(best_metrics["latency_pred_ms"]),
                evaluations=eval_count,
                pareto_size=len(front),
                l1_candidates=sum(1 for s in scores if s.get("acc_source") == "l1"),
                l2_candidates=sum(1 for s in scores if s.get("latency_source") == "trt"),
            )
            jsonl.write(
                {
                    "generation": generation,
                    "best_arch": encoding_to_dict(best_arch),
                    "best_metrics": best_metrics,
                    "evaluations": eval_count,
                    "front_size": len(front),
                }
            )
        _save_search_state(
            run_dir=run_paths.run_dir,
            generation=generation,
            seed=seed,
            macro=macro,
            population=population,
            scores=scores,
            cache_l0=cache_l0,
            cache_l1=cache_l1,
            cache_l2=cache_l2,
            rng=rng,
            eval_count=eval_count,
            oracle=oracle,
        )

        if time.time() - start > budget_seconds:
            break

    top_candidates, selection = _build_selection(
        seen_archs=seen_archs,
        cache_l0=cache_l0,
        cache_l1=cache_l1,
        cache_l2=cache_l2,
        cfg=selection_cfg,
    )
    topk_payload = {
        "selection": selection,
        "top_k": top_candidates,
        "count": len(top_candidates),
    }
    (run_paths.run_dir / "topk_candidates.json").write_text(
        json.dumps(topk_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    final_obj = {
        "acc_mean": float(best_metrics["acc_mean"]),
        "acc_min": float(best_metrics["acc_min"]),
        "latency_ms": float(best_metrics["latency_pred_ms"]),
    }
    best_payload = {
        "arch": encoding_to_dict(best_arch),
        "metrics": best_metrics,
        "objectives": final_obj,
        "selection": selection,
        "top_k": top_candidates,
    }

    best_candidate_path = run_paths.run_dir / "best_candidate.json"
    save_encoding_json(best_arch, best_candidate_path)
    with (run_paths.run_dir / "search_result.json").open("w", encoding="utf-8") as f:
        json.dump(best_payload, f, ensure_ascii=False, indent=2)

    return best_arch, best_metrics, eval_count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--time_budget_hours", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.time_budget_hours is not None:
        cfg.setdefault("search", {})["time_budget_hours"] = args.time_budget_hours

    _run_search(cfg)


if __name__ == "__main__":
    main()
