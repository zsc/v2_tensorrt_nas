from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from nas.export.onnx_export import export_onnx_classification
from nas.export.trt_build import build_engine_from_onnx
from nas.export.trt_measure import measure_engine_file
from nas.finalize.report import write_report_json, write_report_md
from nas.finalize.train_from_scratch import TrainConfig, build_test_loader, eval_accuracy, train_one_dataset
from nas.spaces.cifar_space import CifarSearchSpace
from nas.spaces.encoding import MacroSpec, load_encoding_json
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


def run_finalize(cfg: dict[str, Any]) -> Path:
    seed = int(get(cfg, "seed", 0))
    set_seed(seed)
    device = torch.device(str(get(cfg, "device", "cuda" if torch.cuda.is_available() else "cpu")))
    run_paths = resolve_run_paths(cfg)

    macro_cfg = _macro_from_cfg(cfg)

    fin = cfg["finalize"]
    arch_json = Path(str(fin["arch_json"]))
    enc = load_encoding_json(arch_json)
    if enc.macro != macro_cfg:
        print("WARN: encoding macro != config macro; using encoding macro for decode.", flush=True)
    macro = enc.macro

    space = CifarSearchSpace(macro=macro)
    arch = space.decode(enc)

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
    test_loaders = {ds: build_test_loader(dataset_id=ds, root=root, use_fake=use_fake, batch_size=batch_size, num_workers=num_workers) for ds in loaders}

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

    results: dict[str, Any] = {
        "seed": seed,
        "arch_json": str(arch_json),
        "encoding": enc,
        "macro": macro,
        "train_cfg": train_cfg,
        "trt": {"fp16": fp16, "workspace_mb": workspace_mb, "warmup_iters": warmup_iters, "measure_iters": measure_iters},
        "per_dataset": {},
    }

    # JSON serialization: convert dataclasses to dicts.
    from nas.spaces.encoding import encoding_to_dict

    results["encoding"] = encoding_to_dict(enc)
    results["macro"] = {
        "stem_out": macro.stem_out,
        "stage_blocks": list(macro.stage_blocks),
        "stage_base_channels": list(macro.stage_base_channels),
        "stage_downsample": list(macro.stage_downsample),
        "width_multipliers": list(macro.width_multipliers),
    }
    results["train_cfg"] = train_cfg.__dict__

    for dataset_id in ("svhn", "cifar10", "cifar100"):
        print(f"== Train from scratch: {dataset_id} ==", flush=True)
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

        ckpt_path = run_paths.run_dir / f"model_{dataset_id}.pt"
        torch.save({"arch_json": str(arch_json), "dataset_id": dataset_id, "state_dict": model.state_dict(), "stats": stats}, ckpt_path)

        # Export ONNX (CPU)
        model_cpu = model.to("cpu")
        onnx_path = run_paths.run_dir / f"model_{dataset_id}.onnx"
        export_onnx_classification(model=model_cpu, onnx_path=onnx_path)

        # TensorRT build + measure
        engine_path = run_paths.run_dir / f"model_{dataset_id}.engine"
        build_engine_from_onnx(onnx_path=onnx_path, engine_path=engine_path, fp16=fp16, workspace_mb=workspace_mb)
        lat = measure_engine_file(engine_path=engine_path, warmup_iters=warmup_iters, measure_iters=measure_iters)

        results["per_dataset"][dataset_id] = {
            **stats,
            "onnx": str(onnx_path),
            "engine": str(engine_path),
            "latency_ms_mean": float(lat["latency_ms_mean"]),
            "latency_ms_p50": float(lat["latency_ms_p50"]),
            "latency_ms_p90": float(lat["latency_ms_p90"]),
        }

    report_json = run_paths.run_dir / "report.json"
    report_md = run_paths.run_dir / "report.md"
    write_report_json(report_json, results)
    write_report_md(
        report_md,
        title="Finalize Report",
        lines=[
            f"- Run dir: `{run_paths.run_dir}`",
            f"- Arch: `{arch_json}`",
            "",
            "## Results",
        ]
        + [
            f"- {ds}: val_acc={results['per_dataset'][ds]['val_acc']:.4f}, test_acc={results['per_dataset'][ds]['test_acc']:.4f}, "
            f"lat_mean_ms={results['per_dataset'][ds]['latency_ms_mean']:.3f}"
            for ds in ("svhn", "cifar10", "cifar100")
        ],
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

