from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import math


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


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _collect_entry(run_dir: Path) -> LeaderboardEntry | None:
    search_result_path = run_dir / "search_result.json"
    if not search_result_path.exists():
        return None

    search_result = _load_json(search_result_path)
    if search_result is None:
        return None

    metrics = search_result.get("metrics", {}) if isinstance(search_result, dict) else {}
    objectives = search_result.get("objectives", {}) if isinstance(search_result, dict) else {}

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


def _fmt_float(value: float | None, precision: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{precision}f}"


def _is_valid_run_dir(path: Path) -> bool:
    return path.is_dir() and (path / "search_result.json").exists()


def collect_entries(root: Path, prefix: str, include_all: bool) -> list[LeaderboardEntry]:
    entries: list[LeaderboardEntry] = []
    candidates = [p for p in sorted(root.iterdir()) if p.is_dir() and (include_all or p.name.startswith(prefix))]
    for candidate in candidates:
        if not _is_valid_run_dir(candidate):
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


def render_markdown(entries: list[LeaderboardEntry], output_path: Path, top_k: int) -> None:
    lines: list[str] = [
        "# Leaderboard",
        "",
        f"更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "刷榜规则说明: 以 `acc_mean` 降序为第一优先，`latency_ms` 升序为第二优先。",
        "",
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

    lines.extend([
        "",
        "## All Runs",
        "| Run | Seed | Acc Mean | Acc Min | Latency | SVHN | CIFAR10 | CIFAR100 | Search Result |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])

    for entry in ranked_entries:
        lines.append(
            f"| `{entry.run_name}` | {entry.seed if entry.seed is not None else '-'} | {_fmt_float(entry.acc_mean)} | {_fmt_float(entry.acc_min)} | {_fmt_float(entry.latency_ms)} "
            f"| {_fmt_float(entry.acc_svhn)} | {_fmt_float(entry.acc_cifar10)} | {_fmt_float(entry.acc_cifar100)} | [search_result]({entry.search_result.as_posix()}) |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", default="outputs", help="目录根路径，默认 outputs")
    parser.add_argument("--prefix", default="search_lb", help="搜索结果目录前缀，默认 search_lb")
    parser.add_argument("--include-all", action="store_true", help="包含 outputs 下所有含 search_result.json 的目录")
    parser.add_argument("--top-k", type=int, default=20, help="Top 榜展示数量")
    parser.add_argument("--output", default="leaderboard.md", help="输出 Markdown 文件路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.roots)
    output_path = Path(args.output)
    entries = collect_entries(root=root, prefix=args.prefix, include_all=bool(args.include_all))
    render_markdown(entries=entries, output_path=output_path, top_k=max(0, args.top_k))


if __name__ == "__main__":
    main()
