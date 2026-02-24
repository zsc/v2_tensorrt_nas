from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from nas.export.onnx_export import export_onnx_classification
from nas.export.trt_build import TrtBuildError, build_engine_from_onnx
from nas.export.trt_measure import TrtMeasureError, measure_engine_file
from nas.finalize.report import write_report_json, write_report_md
from nas.finalize.train_from_scratch import TrainConfig, build_test_loader, eval_accuracy, train_one_dataset
from nas.spaces.cifar_space import CifarSearchSpace
from nas.spaces.encoding import (
    ArchEncoding,
    ArchSpec,
    MacroSpec,
    encoding_from_dict,
    encoding_to_dict,
    load_encoding_json,
)
from nas.utils.config import get, load_config, resolve_run_paths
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


def _load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _lat_or_text(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f}"


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _conv_out_dim(in_dim: int, k: int, stride: int, pad: int) -> int:
    return (in_dim + 2 * pad - k) // stride + 1


def _estimate_flops(arch: ArchSpec, *, fc_classes: int = 100) -> float:
    """Very small and conservative FLOPs estimator for reporting."""
    h = 32
    w = 32

    flops = 0.0
    stem_in = 3
    stem_k = int(arch.stem.kernel)
    stem_stride = int(arch.stem.stride)
    stem_out = int(arch.stem.out_channels)
    stem_oh = _conv_out_dim(h, stem_k, stem_stride, stem_k // 2)
    stem_ow = _conv_out_dim(w, stem_k, stem_stride, stem_k // 2)
    flops += float(stem_in * stem_out * stem_k * stem_k * stem_oh * stem_ow)
    h = stem_oh
    w = stem_ow
    cin = stem_out

    for stage in arch.stages:
        for blk in stage.blocks:
            cout = int(blk.out_channels)
            stride = int(blk.stride)
            if blk.op == "skip":
                h = _conv_out_dim(h, 1, stride, 0)
                w = _conv_out_dim(w, 1, stride, 0)
                cin = cout
                continue

            k = int(blk.kernel or 3)
            exp = int(blk.expansion or 1)
            use_se = bool(blk.se)
            oh = _conv_out_dim(h, k, stride, k // 2)
            ow = _conv_out_dim(w, k, stride, k // 2)
            if blk.op == "conv":
                flops += float(cin * cout * k * k * oh * ow)
            elif blk.op == "mbconv":
                mid = cin * exp
                flops += float(cin * mid * oh * ow)
                flops += float(mid * k * k * oh * ow)
                flops += float(mid * cout * oh * ow)
                if use_se:
                    hidden = max(1.0, float(mid) / 4.0)
                    flops += float(mid * hidden + hidden * mid)
            h = oh
            w = ow
            cin = cout

    flops += float(cin * fc_classes)
    return flops


def _iter_candidate_records(cfg: dict[str, Any], run_paths: Path) -> list[tuple[str, dict[str, Any]]]:
    fin = cfg["finalize"]
    records: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()

    def add_item(source: str, item: dict[str, Any], idx: int) -> None:
        if not isinstance(item, dict):
            return
        payload = dict(item)
        if "source_file" not in payload:
            payload["source_file"] = source
        if "item_index" not in payload:
            payload["item_index"] = idx
        key = json.dumps(payload.get("arch", payload), sort_keys=True, ensure_ascii=False)
        if key in seen:
            return
        seen.add(key)
        records.append((source, payload))

    # Candidate list from explicit candidate json file.
    explicit_path = fin.get("candidates_json")
    if isinstance(explicit_path, str):
        obj = _load_json(Path(explicit_path))
        if isinstance(obj, dict):
            if isinstance(obj.get("top_k"), list):
                for i, item in enumerate(obj["top_k"]):
                    add_item("candidates_json", item if isinstance(item, dict) else {}, i)
            elif isinstance(obj.get("top_k_candidates"), list):
                for i, item in enumerate(obj["top_k_candidates"]):
                    add_item("candidates_json", item if isinstance(item, dict) else {}, i)
            elif isinstance(obj.get("candidates"), list):
                for i, item in enumerate(obj["candidates"]):
                    add_item("candidates_json", item if isinstance(item, dict) else {}, i)
            elif isinstance(obj, dict) and isinstance(obj.get("version"), int):
                add_item("candidates_json", obj, 0)
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                add_item("candidates_json", item if isinstance(item, dict) else {}, i)

    # Backward-compatible: treat arch_json as a single path or as search_result-like object.
    arch_json = None
    raw_arch_json = fin.get("arch_json")
    if isinstance(raw_arch_json, str):
        arch_json = Path(raw_arch_json)

    if arch_json is not None and arch_json.exists():
        obj = _load_json(arch_json)
        if isinstance(obj, dict):
            if isinstance(obj.get("top_k"), list):
                for i, item in enumerate(obj["top_k"]):
                    if isinstance(item, dict):
                        add_item("arch_json", item, i)
            elif isinstance(obj.get("top_k_candidates"), list):
                for i, item in enumerate(obj["top_k_candidates"]):
                    if isinstance(item, dict):
                        add_item("arch_json", item, i)
            elif isinstance(obj.get("candidates"), list):
                for i, item in enumerate(obj["candidates"]):
                    if isinstance(item, dict):
                        add_item("arch_json", item, i)
            elif isinstance(obj, dict) and isinstance(obj.get("version"), int):
                add_item("arch_json", obj, 0)
            elif isinstance(obj, dict) and isinstance(obj.get("arch"), dict):
                add_item("arch_json", obj, 0)
            else:
                add_item("arch_json", {"arch": obj}, 0)
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                if isinstance(item, dict):
                    add_item("arch_json", item, i)
        else:
            add_item("arch_json", {"arch": obj}, 0)

    if not records and arch_json is not None:
        add_item("arch_json", {"arch": None}, 0)

    # Limit candidate count for long candidate lists.
    limit = int(fin.get("candidate_limit", 20))
    if limit > 0:
        records = records[:limit]
    return records


def _resolve_candidate(
    item: dict[str, Any],
) -> tuple[ArchEncoding | None, dict[str, Any]]:
    if not isinstance(item, dict):
        return None, {}

    if "arch" in item and isinstance(item["arch"], dict):
        try:
            return encoding_from_dict(item["arch"]), dict(item.get("metrics") or {})
        except Exception:
            return None, {}

    for candidate_field in ("candidate", "encoding", "encoding_json"):
        val = item.get(candidate_field)
        if isinstance(val, dict):
            try:
                return encoding_from_dict(val), dict(item.get("metrics") or {})
            except Exception:
                return None, {}

    return None, {}


@dataclass(frozen=True)
class CandidateResult:
    index: int
    label: str
    encoding: dict[str, Any]
    source: str
    search_metrics: dict[str, Any]
    flops: float
    per_dataset: dict[str, dict[str, Any]]
    latency_pred_ms: float | None
    latency_measured_ms: float | None
    latency_error_abs: float | None
    latency_error_rel: float | None


def run_finalize(cfg: dict[str, Any]) -> Path:
    seed = int(get(cfg, "seed", 0))
    set_seed(seed)
    device = torch.device(str(get(cfg, "device", "cuda" if torch.cuda.is_available() else "cpu")))
    run_paths = resolve_run_paths(cfg)

    macro_cfg = _macro_from_cfg(cfg)

    fin = cfg["finalize"]
    candidate_records = _iter_candidate_records(cfg, run_paths.run_dir)
    if not candidate_records:
        raise RuntimeError(
            "No candidates provided to finalize. Set finalize.arch_json or finalize.candidates_json."
        )

    data_cfg = cfg["data"]
    root = str(data_cfg.get("root", "data"))
    use_fake = bool(data_cfg.get("use_fake", False))
    batch_size = int(data_cfg.get("batch_size", 128))
    num_workers = int(data_cfg.get("num_workers", 2))
    val_fraction = float(data_cfg.get("val_fraction", 0.1))

    from nas.train.dataloaders import build_dataloaders

    loaders = build_dataloaders(
        root=root,
        use_fake=use_fake,
        batch_size=batch_size,
        num_workers=num_workers,
        val_fraction=val_fraction,
        seed=seed,
    )
    test_loaders = {
        ds: build_test_loader(dataset_id=ds, root=root, use_fake=use_fake, batch_size=batch_size, num_workers=num_workers)
        for ds in loaders
    }

    train_cfg = TrainConfig(
        epochs=int(fin.get("epochs", 100)),
        lr=float(fin.get("lr", 0.05)),
        momentum=float(fin.get("momentum", 0.9)),
        weight_decay=float(fin.get("weight_decay", 5e-4)),
        log_every=int(fin.get("log_every", 50)),
    )
    fp16 = bool(fin.get("fp16", True))
    workspace_mb = int(fin.get("workspace_mb", 1024))
    warmup_iters = int(fin.get("warmup_iters", 200))
    measure_iters = int(fin.get("measure_iters", 1000))

    candidate_payloads: list[CandidateResult] = []
    for index, (source, item) in enumerate(candidate_records):
        enc, search_metrics = _resolve_candidate(item)
        if enc is None:
            try:
                raw_arch_json = fin.get("arch_json")
                if isinstance(raw_arch_json, str):
                    arch_json = Path(raw_arch_json)
                else:
                    arch_json = None
                if arch_json is not None and arch_json.exists():
                    enc = load_encoding_json(arch_json)
                else:
                    raise RuntimeError(f"Invalid candidate record in {source}")
            except Exception as exc:
                raise RuntimeError(f"Failed to load candidate[{index}] from {source}: {exc}") from exc

        if enc.macro != macro_cfg:
            print(f"WARN: candidate[{index}] macro != config macro; using candidate macro for decode.", flush=True)

        space = CifarSearchSpace(macro=enc.macro)
        arch = space.decode(enc)
        per_dataset: dict[str, dict[str, Any]] = {}

        candidate_label = str(item.get("label", f"candidate_{index:02d}"))
        cand_prefix = f"cand_{index:02d}_{candidate_label.replace(' ', '_')[:20]}"

        for dataset_id in ("svhn", "cifar10", "cifar100"):
            print(f"== Candidate={candidate_label} Train from scratch: {dataset_id} ==", flush=True)
            model, stats = train_one_dataset(
                arch=arch,
                dataset_id=dataset_id,  # type: ignore[arg-type]
                train_loader=loaders[dataset_id].train,
                val_loader=loaders[dataset_id].val,
                device=device,
                cfg=train_cfg,
            )

            test_acc = eval_accuracy(model, test_loaders[dataset_id], device=device)
            stats["test_acc"] = float(test_acc)

            ckpt_path = run_paths.run_dir / f"{cand_prefix}_{dataset_id}.pt"
            torch.save(
                {"candidate_label": candidate_label, "dataset_id": dataset_id, "state_dict": model.state_dict(), "stats": stats},
                ckpt_path,
            )

            model_cpu = model.to("cpu")
            onnx_path = run_paths.run_dir / f"{cand_prefix}_{dataset_id}.onnx"
            export_onnx_classification(model=model_cpu, onnx_path=onnx_path)

            engine_path = run_paths.run_dir / f"{cand_prefix}_{dataset_id}.engine"
            try:
                build_engine_from_onnx(
                    onnx_path=onnx_path,
                    engine_path=engine_path,
                    fp16=fp16,
                    workspace_mb=workspace_mb,
                )
                lat = measure_engine_file(
                    engine_path=engine_path,
                    warmup_iters=warmup_iters,
                    measure_iters=measure_iters,
                )
                trt_error = None
                latency_ms_mean = float(lat["latency_ms_mean"])
                latency_ms_p50 = float(lat["latency_ms_p50"])
                latency_ms_p90 = float(lat["latency_ms_p90"])
            except (TrtBuildError, TrtMeasureError, RuntimeError, OSError, ValueError) as exc:
                print(f"WARN: TensorRT failed for {candidate_label}/{dataset_id}: {exc}", flush=True)
                trt_error = str(exc)
                latency_ms_mean = None
                latency_ms_p50 = None
                latency_ms_p90 = None

            per_dataset[dataset_id] = {
                **stats,
                "onnx": str(onnx_path),
                "engine": str(engine_path),
                "checkpoint": str(ckpt_path),
                "latency_ms_mean": latency_ms_mean,
                "latency_ms_p50": latency_ms_p50,
                "latency_ms_p90": latency_ms_p90,
                "trt_error": trt_error,
            }

        measured = [
            _safe_float(per_dataset[ds]["latency_ms_mean"])
            for ds in ("svhn", "cifar10", "cifar100")
            if _safe_float(per_dataset[ds]["latency_ms_mean"]) is not None
        ]
        measured_ms = float(sum(measured) / len(measured)) if measured else None
        pred_ms = _safe_float(search_metrics.get("latency_pred_ms"))
        rel_error: float | None = None
        abs_error: float | None = None
        if pred_ms is not None and measured_ms is not None:
            abs_error = float(abs(measured_ms - pred_ms))
            if pred_ms > 0:
                rel_error = float(abs_error / pred_ms)

        flops = _estimate_flops(arch, fc_classes=100)
        candidate_payloads.append(
            CandidateResult(
                index=index,
                label=candidate_label,
                encoding=encoding_to_dict(enc),
                source=source,
                search_metrics=dict(search_metrics),
                flops=flops,
                per_dataset=per_dataset,
                latency_pred_ms=pred_ms,
                latency_measured_ms=measured_ms,
                latency_error_abs=abs_error,
                latency_error_rel=rel_error,
            )
        )

    candidate_json = [payload.__dict__ for payload in candidate_payloads]
    for item in candidate_json:
        item["per_dataset"] = dict(item["per_dataset"])

    best_candidate = candidate_payloads[0] if candidate_payloads else None
    best_metrics = best_candidate.search_metrics if best_candidate is not None else {}
    best_lat = best_candidate.latency_pred_ms if best_candidate is not None else None

    results: dict[str, Any] = {
        "seed": seed,
        "macro": {
            "stem_out": macro_cfg.stem_out,
            "stage_blocks": list(macro_cfg.stage_blocks),
            "stage_base_channels": list(macro_cfg.stage_base_channels),
            "stage_downsample": list(macro_cfg.stage_downsample),
            "width_multipliers": list(macro_cfg.width_multipliers),
        },
        "train_cfg": train_cfg.__dict__,
        "trt": {
            "fp16": fp16,
            "workspace_mb": workspace_mb,
            "warmup_iters": warmup_iters,
            "measure_iters": measure_iters,
        },
        "finalize_cfg": {
            "candidate_limit": int(fin.get("candidate_limit", 20)),
            "candidate_count": len(candidate_payloads),
        },
        "candidates": candidate_json,
        "best_candidate_label": best_candidate.label if best_candidate is not None else None,
        "best_search_metrics": best_metrics,
        "best_latency_pred_ms": best_lat,
    }
    if best_candidate is not None:
        results["best_candidate"] = best_candidate.encoding

    report_json = run_paths.run_dir / "report.json"
    report_md = run_paths.run_dir / "report.md"
    write_report_json(report_json, results)

    report_lines: list[str] = [
        "# Finalize Report",
        "",
        f"- Run dir: `{run_paths.run_dir}`",
        f"- Candidate count: `{results['finalize_cfg']['candidate_count']}`",
        "",
        "## Selected Candidates",
    ]

    for item in candidate_json:
        pred_latency = item.get("latency_pred_ms")
        measured_latency = item.get("latency_measured_ms")
        rel_err = item.get("latency_error_rel")
        report_lines.append("")
        report_lines.append(f"### Candidate {item['index']:02d} · `{item['label']}`")
        report_lines.append(
            f"- Source: {item['source']} | Params/FLOPs: `{item['per_dataset']['svhn'].get('params', 'N/A')} params` (svhn) | "
            f"`{item['flops'] / 1e6:.2f} MFLOPs`"
        )
        report_lines.append(
            f"- Latency pred/measure: `{_lat_or_text(pred_latency)}` / `{_lat_or_text(measured_latency)}` ms"
        )
        report_lines.append(f"- Latency rel error: `{_lat_or_text(rel_err)}`")
        for ds in ("svhn", "cifar10", "cifar100"):
            report_lines.append(
                f"- {ds}: val_acc={_lat_or_text(item['per_dataset'][ds].get('val_acc', None))}, "
                f"test_acc={_lat_or_text(item['per_dataset'][ds].get('test_acc', None))}, "
                f"lat_mean_ms={_lat_or_text(item['per_dataset'][ds].get('latency_ms_mean', None))}"
            )
            if item['per_dataset'][ds].get("trt_error"):
                report_lines.append(f"  - TRT error: `{item['per_dataset'][ds]['trt_error']}`")

    write_report_md(report_md, title="Finalize Report", lines=report_lines)

    # Legacy single candidate compatibility.
    if best_candidate is not None:
        best_payload_path = run_paths.run_dir / "best_candidate.json"
        (best_payload_path).write_text(
            json.dumps(best_candidate.encoding, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return report_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_finalize(cfg)


if __name__ == "__main__":
    main()
