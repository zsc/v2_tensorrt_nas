from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LeaderboardEntry:
    run_name: str
    run_dir: Path
    search_result: Path
    best_candidate: Path | None
    seed: int | None
    generation: int | None
    eval_count: int | None
    acc_svhn: float | None
    acc_cifar10: float | None
    acc_cifar100: float | None
    acc_mean: float
    acc_min: float
    latency_ms: float | None
    updated_at: str
    l1_candidates: int | None = None
    l2_candidates: int | None = None


@dataclass(frozen=True)
class ModelLeaderboardEntry:
    run_name: str
    run_dir: Path
    source: str
    label: str
    signature: str | None
    seed: int | None
    generation: int | None
    eval_count: int | None
    acc_svhn: float | None
    acc_cifar10: float | None
    acc_cifar100: float | None
    acc_mean: float
    acc_min: float
    latency_ms: float | None
    updated_at: str


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(obj, dict):
        return obj
    return None


def _fmt_float(value: float | None, precision: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{precision}f}"


def _is_valid_run_dir(path: Path) -> bool:
    return path.is_dir() and (path / "search_result.json").exists()


def _encoding_signature_from_dict(enc: Any) -> str | None:
    if not isinstance(enc, dict):
        return None
    try:
        macro = enc.get("macro", {})
        if not isinstance(macro, dict):
            return None
        signature = (
            int(macro.get("stem_out", 0)),
            tuple(int(x) for x in macro.get("stage_blocks", ())),
            tuple(int(x) for x in macro.get("stage_base_channels", ())),
            tuple(bool(x) for x in macro.get("stage_downsample", ())),
            tuple(float(x) for x in macro.get("width_multipliers", ())),
            tuple(
                (
                    int(item.get("stage_index", -1)),
                    float(item.get("width_mult", 1.0)),
                    int(item.get("out_channels", 0)),
                )
                for item in enc.get("stage_widths", [])
            ),
            tuple(
                (
                    int(item.get("stage_index", -1)),
                    int(item.get("block_index", -1)),
                    int(item.get("op_id", 0)),
                    int(item.get("se", 0)),
                )
                for item in enc.get("blocks", [])
            ),
        )
        return str(signature)
    except Exception:
        return None


def _collect_entry(run_dir: Path) -> LeaderboardEntry | None:
    search_result_path = run_dir / "search_result.json"
    if not search_result_path.exists():
        return None

    search_result = _load_json(search_result_path)
    if search_result is None:
        return None

    metrics = search_result.get("metrics", {})
    objectives = search_result.get("objectives", {})
    if not isinstance(metrics, dict):
        metrics = {}
    if not isinstance(objectives, dict):
        objectives = {}

    state = _load_json(run_dir / "search_state.json")
    state_generation: int | None = None
    state_seed: int | None = None
    state_eval_count: int | None = None
    state_l1: int | None = None
    state_l2: int | None = None

    if isinstance(state, dict):
        state_generation = int(state.get("generation", 0)) if isinstance(state.get("generation"), int) else None
        state_seed = int(state.get("seed", 0)) if isinstance(state.get("seed"), int) else None
        state_eval_count = int(state.get("eval_count", 0)) if isinstance(state.get("eval_count"), int) else None
        state_l1 = int(state.get("l1", 0)) if isinstance(state.get("l1"), int) else None
        state_l2 = int(state.get("l2", 0)) if isinstance(state.get("l2"), int) else None

    updated_timestamp = datetime.fromtimestamp(search_result_path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    best_candidate = run_dir / "best_candidate.json"
    best_candidate = best_candidate if best_candidate.exists() else None

    return LeaderboardEntry(
        run_name=run_dir.name,
        run_dir=run_dir,
        search_result=search_result_path,
        best_candidate=best_candidate,
        seed=state_seed,
        generation=state_generation,
        eval_count=state_eval_count,
        acc_svhn=_safe_float(metrics.get("acc_svhn")),
        acc_cifar10=_safe_float(metrics.get("acc_cifar10")),
        acc_cifar100=_safe_float(metrics.get("acc_cifar100")),
        acc_mean=_safe_float(objectives.get("acc_mean")) or 0.0,
        acc_min=_safe_float(objectives.get("acc_min")) or 0.0,
        latency_ms=_safe_float(objectives.get("latency_ms")),
        updated_at=updated_timestamp,
        l1_candidates=state_l1,
        l2_candidates=state_l2,
    )


def _collect_metrics(item: Any) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if not isinstance(item, dict):
        return metrics
    raw_metrics = item.get("metrics")
    if isinstance(raw_metrics, dict):
        metrics.update(raw_metrics)
    for key in ("acc_svhn", "acc_cifar10", "acc_cifar100", "acc_mean", "acc_min", "latency_pred_ms"):
        if key in item:
            metrics[key] = item[key]
    return metrics


def _candidate_to_model_entry(
    *,
    run_name: str,
    run_dir: Path,
    seed: int | None,
    generation: int | None,
    eval_count: int | None,
    source: str,
    label: str,
    raw_arch: Any,
    raw_item: Any,
    updated_at: str,
) -> ModelLeaderboardEntry | None:
    if not isinstance(raw_arch, dict):
        return None
    metrics = _collect_metrics(raw_item)
    if not metrics:
        return None

    objectives = raw_item.get("objectives") if isinstance(raw_item, dict) else None
    if isinstance(objectives, dict):
        metrics.update(objectives)

    acc_svhn = _safe_float(metrics.get("acc_svhn"))
    acc_cifar10 = _safe_float(metrics.get("acc_cifar10"))
    acc_cifar100 = _safe_float(metrics.get("acc_cifar100"))
    acc_mean = _safe_float(metrics.get("acc_mean"))
    if acc_mean is None:
        vals = [v for v in (acc_svhn, acc_cifar10, acc_cifar100) if v is not None]
        acc_mean = float(sum(vals) / max(len(vals), 1)) if vals else 0.0
    acc_min = _safe_float(metrics.get("acc_min"))
    if acc_min is None:
        vals = [v for v in (acc_svhn, acc_cifar10, acc_cifar100) if v is not None]
        acc_min = float(min(vals)) if vals else 0.0
    latency_ms = _safe_float(metrics.get("latency_ms"))
    if latency_ms is None:
        latency_ms = _safe_float(metrics.get("latency_pred_ms"))

    return ModelLeaderboardEntry(
        run_name=run_name,
        run_dir=run_dir,
        source=source,
        label=label,
        signature=_encoding_signature_from_dict(raw_arch),
        seed=seed,
        generation=generation,
        eval_count=eval_count,
        acc_svhn=acc_svhn,
        acc_cifar10=acc_cifar10,
        acc_cifar100=acc_cifar100,
        acc_mean=acc_mean,
        acc_min=acc_min,
        latency_ms=latency_ms,
        updated_at=updated_at,
    )


def _collect_model_entries_for_run(
    run_dir: Path,
    seed: int | None,
    generation: int | None,
    eval_count: int | None,
    include_pareto: bool,
    updated_at: str,
) -> list[ModelLeaderboardEntry]:
    entries: list[ModelLeaderboardEntry] = []

    search_result = _load_json(run_dir / "search_result.json")
    if isinstance(search_result, dict) and isinstance(search_result.get("arch"), dict):
        item = _candidate_to_model_entry(
            run_name=run_dir.name,
            run_dir=run_dir,
            seed=seed,
            generation=generation,
            eval_count=eval_count,
            source="search_result",
            label="best",
            raw_arch=search_result.get("arch"),
            raw_item=search_result,
            updated_at=updated_at,
        )
        if item is not None:
            entries.append(item)

    topk_path = run_dir / "topk_candidates.json"
    topk_payload = _load_json(topk_path)
    if isinstance(topk_payload, dict):
        top_k_candidates = topk_payload.get("top_k")
        if isinstance(top_k_candidates, list):
            for i, item_obj in enumerate(top_k_candidates):
                if not isinstance(item_obj, dict):
                    continue
                label = str(item_obj.get("label", f"topk_{i:03d}"))
                arch = item_obj.get("arch")
                if not isinstance(arch, dict):
                    continue
                candidate = _candidate_to_model_entry(
                    run_name=run_dir.name,
                    run_dir=run_dir,
                    seed=seed,
                    generation=generation,
                    eval_count=eval_count,
                    source="topk",
                    label=label,
                    raw_arch=arch,
                    raw_item=item_obj,
                    updated_at=updated_at,
                )
                if candidate is not None:
                    entries.append(candidate)

        selection = topk_payload.get("selection")
        if isinstance(selection, dict):
            for sel_label, sel_item in selection.items():
                if not isinstance(sel_item, dict):
                    continue
                sel_arch = sel_item.get("arch")
                if not isinstance(sel_arch, dict):
                    continue
                candidate = _candidate_to_model_entry(
                    run_name=run_dir.name,
                    run_dir=run_dir,
                    seed=seed,
                    generation=generation,
                    eval_count=eval_count,
                    source="selection",
                    label=f"selection:{sel_label}",
                    raw_arch=sel_arch,
                    raw_item=sel_item,
                    updated_at=updated_at,
                )
                if candidate is not None:
                    entries.append(candidate)

    if include_pareto and (run_dir / "pareto_front.jsonl").exists():
        pareto_payload = (run_dir / "pareto_front.jsonl").read_text(encoding="utf-8")
        for raw in pareto_payload.splitlines():
            row = raw.strip()
            if not row:
                continue
            try:
                obj = json.loads(row)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            if not isinstance(obj.get("arch"), dict):
                continue
            candidate = _candidate_to_model_entry(
                run_name=run_dir.name,
                run_dir=run_dir,
                seed=seed,
                generation=generation,
                eval_count=eval_count,
                source="pareto_front",
                label="pareto",
                raw_arch=obj.get("arch"),
                raw_item=obj,
                updated_at=updated_at,
            )
            if candidate is not None:
                entries.append(candidate)

    return entries


def _collect_model_entries(
    root: Path,
    prefix: str,
    include_all: bool,
    include_pareto: bool,
) -> list[ModelLeaderboardEntry]:
    run_entries: list[ModelLeaderboardEntry] = []
    for run_dir in sorted(root.iterdir()):
        if not _is_valid_run_dir(run_dir):
            continue
        if not include_all and not run_dir.name.startswith(prefix):
            continue

        state = _load_json(run_dir / "search_state.json")
        state_seed: int | None = None
        state_generation: int | None = None
        state_eval_count: int | None = None
        if isinstance(state, dict):
            if isinstance(state.get("seed"), int):
                state_seed = int(state["seed"])
            if isinstance(state.get("generation"), int):
                state_generation = int(state["generation"])
            if isinstance(state.get("eval_count"), int):
                state_eval_count = int(state["eval_count"])

        updated_timestamp = datetime.fromtimestamp(
            (run_dir / "search_result.json").stat().st_mtime,
            tz=timezone.utc,
        ).strftime("%Y-%m-%d %H:%M:%S")

        run_entries.extend(
            _collect_model_entries_for_run(
                run_dir=run_dir,
                seed=state_seed,
                generation=state_generation,
                eval_count=state_eval_count,
                include_pareto=include_pareto,
                updated_at=updated_timestamp,
            )
        )

    dedup: dict[str, ModelLeaderboardEntry] = {}
    for entry in run_entries:
        sig = entry.signature or entry.run_name + "/" + entry.label
        if sig not in dedup:
            dedup[sig] = entry
            continue
        prev = dedup[sig]
        prev_key = (-prev.acc_mean, prev.latency_ms if prev.latency_ms is not None else float("inf"))
        cur_key = (-entry.acc_mean, entry.latency_ms if entry.latency_ms is not None else float("inf"))
        if cur_key < prev_key:
            dedup[sig] = entry

    return list(dedup.values())


def collect_entries(root: Path, prefix: str, include_all: bool) -> list[LeaderboardEntry]:
    entries: list[LeaderboardEntry] = []
    for candidate in sorted(root.iterdir()):
        if not _is_valid_run_dir(candidate):
            continue
        if not include_all and not candidate.name.startswith(prefix):
            continue
        entry = _collect_entry(candidate)
        if entry is not None:
            entries.append(entry)
    return entries


def sort_entries(entries: list[LeaderboardEntry]) -> list[LeaderboardEntry]:
    def sort_key(entry: LeaderboardEntry) -> tuple[float, float]:
        latency = entry.latency_ms if entry.latency_ms is not None else float("inf")
        return (-entry.acc_mean, latency)

    return sorted(entries, key=sort_key)


def sort_model_entries(entries: list[ModelLeaderboardEntry]) -> list[ModelLeaderboardEntry]:
    def sort_key(entry: ModelLeaderboardEntry) -> tuple[float, float]:
        latency = entry.latency_ms if entry.latency_ms is not None else float("inf")
        return (-entry.acc_mean, latency)

    return sorted(entries, key=sort_key)


def _render_run_markdown(entries: list[LeaderboardEntry], top_k: int) -> list[str]:
    lines: list[str] = [
        "## Top",
        "| Rank | Run | Seed | Generation | Eval Count | acc_svhn | acc_c10 | acc_c100 | acc_mean | acc_min | latency_pred_ms | 更新于 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    ranked_entries = sort_entries(entries)
    for rank, item in enumerate(ranked_entries[:top_k], start=1):
        lines.append(
            f"| {rank} | `{item.run_name}` | {item.seed if item.seed is not None else '-'} | {item.generation if item.generation is not None else '-'} | "
            f"{item.eval_count if item.eval_count is not None else '-'} | {_fmt_float(item.acc_svhn)} | {_fmt_float(item.acc_cifar10)} | {_fmt_float(item.acc_cifar100)} "
            f"| {_fmt_float(item.acc_mean)} | {_fmt_float(item.acc_min)} | {_fmt_float(item.latency_ms)} | {item.updated_at} |"
        )

    lines.extend(
        [
            "",
            "## All Runs",
            "| Run | Seed | Acc Mean | Acc Min | Latency | SVHN | CIFAR10 | CIFAR100 | Search Result |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for entry in ranked_entries:
        lines.append(
            f"| `{entry.run_name}` | {entry.seed if entry.seed is not None else '-'} | {_fmt_float(entry.acc_mean)} | {_fmt_float(entry.acc_min)} | {_fmt_float(entry.latency_ms)} "
            f"| {_fmt_float(entry.acc_svhn)} | {_fmt_float(entry.acc_cifar10)} | {_fmt_float(entry.acc_cifar100)} | [search_result]({entry.search_result.as_posix()}) |"
        )
    return lines


def _render_model_markdown(entries: list[ModelLeaderboardEntry], top_k: int) -> list[str]:
    lines: list[str] = [
        "",
        "## Model Leaderboard",
        "| Rank | Run | Source | Label | Seed | Acc Mean | Acc Min | Latency | acc_svhn | acc_c10 | acc_c100 | Generation | Eval | 更新于 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    ranked_entries = sort_model_entries(entries)
    for rank, item in enumerate(ranked_entries[:top_k], start=1):
        lines.append(
            f"| {rank} | `{item.run_name}` | {item.source} | {item.label} | {item.seed if item.seed is not None else '-'} "
            f"| {_fmt_float(item.acc_mean)} | {_fmt_float(item.acc_min)} | {_fmt_float(item.latency_ms)} | {_fmt_float(item.acc_svhn)} "
            f"| {_fmt_float(item.acc_cifar10)} | {_fmt_float(item.acc_cifar100)} | {item.generation if item.generation is not None else '-'} "
            f"| {item.eval_count if item.eval_count is not None else '-'} | {item.updated_at} |"
        )
    return lines


def render_markdown(
    entries: list[LeaderboardEntry],
    model_entries: list[ModelLeaderboardEntry],
    output_path: Path,
    top_k: int,
    model_top_k: int,
) -> None:
    lines: list[str] = [
        "# Leaderboard",
        "",
        f"更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "刷榜规则说明: 以 `acc_mean` 降序为第一优先，`latency_ms` 升序为第二优先。",
    ]
    lines.extend(_render_run_markdown(entries, top_k))
    lines.extend(_render_model_markdown(model_entries, model_top_k))

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_model_json(entries: list[ModelLeaderboardEntry], output: Path) -> None:
    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_count": len(entries),
        "candidates": [
            {
                "run_name": item.run_name,
                "source": item.source,
                "label": item.label,
                "seed": item.seed,
                "generation": item.generation,
                "eval_count": item.eval_count,
                "acc_svhn": item.acc_svhn,
                "acc_cifar10": item.acc_cifar10,
                "acc_cifar100": item.acc_cifar100,
                "acc_mean": item.acc_mean,
                "acc_min": item.acc_min,
                "latency_ms": item.latency_ms,
                "updated_at": item.updated_at,
                "run_dir": str(item.run_dir),
                "signature": item.signature,
            }
            for item in sort_model_entries(entries)
        ],
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", default="outputs", help="目录根路径，默认 outputs")
    parser.add_argument("--prefix", default="search_lb", help="搜索结果目录前缀，默认 search_lb")
    parser.add_argument("--include-all", action="store_true", help="包含 outputs 下所有含 search_result.json 的目录")
    parser.add_argument("--top-k", type=int, default=20, help="Top 榜展示数量")
    parser.add_argument("--output", default="leaderboard.md", help="输出 Markdown 文件路径")
    parser.add_argument("--model-top-k", type=int, default=200, help="模型级 Top 展示数量")
    parser.add_argument("--model-output-json", default="leaderboard_models.json", help="模型级榜单输出 json 路径")
    parser.add_argument(
        "--include-pareto",
        action="store_true",
        help="包含 pareto_front.jsonl 中的候选（可能会显著增大榜单）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.roots)
    output_path = Path(args.output)
    model_output_json = Path(args.model_output_json)

    entries = collect_entries(root=root, prefix=args.prefix, include_all=bool(args.include_all))
    model_entries = _collect_model_entries(
        root=root,
        prefix=args.prefix,
        include_all=bool(args.include_all),
        include_pareto=bool(args.include_pareto),
    )

    render_markdown(
        entries=entries,
        model_entries=model_entries,
        output_path=output_path,
        top_k=max(0, args.top_k),
        model_top_k=max(0, args.model_top_k),
    )
    _write_model_json(entries=model_entries, output=model_output_json)


if __name__ == "__main__":
    main()
