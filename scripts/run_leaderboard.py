from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def make_search_config(base_cfg: dict, *, run_name: str, seed: int, time_budget_hours: float) -> dict:
    cfg = dict(base_cfg)
    cfg["seed"] = seed
    cfg["run"] = dict(cfg.get("run", {}))
    cfg["run"]["name"] = run_name
    cfg["run"]["out_dir"] = str(cfg["run"].get("out_dir", "outputs"))
    cfg["search"] = dict(cfg.get("search", {}))
    cfg["search"]["l1"] = dict(cfg["search"].get("l1", {}))
    cfg["search"]["l2"] = dict(cfg["search"].get("l2", {}))
    cfg["search"]["time_budget_hours"] = float(time_budget_hours)
    return cfg


def run_round(base_cfg: dict, *, run_name: str, seed: int, time_budget_hours: float, use_tmp: bool) -> int:
    payload = make_search_config(base_cfg, run_name=run_name, seed=seed, time_budget_hours=time_budget_hours)

    config_path = Path(f"/tmp/{run_name}_search_leaderboard.yaml")
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "nas.search.evo",
        "--config",
        str(config_path),
        "--time_budget_hours",
        str(time_budget_hours),
    ]
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        return proc.returncode

    if use_tmp:
        config_path.unlink(missing_ok=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", default="configs/search_smoke.yaml")
    parser.add_argument("--prefix", default="search_lb")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--time-budget-hours", type=float, default=0.001)
    parser.add_argument("--keep-temp-config", action="store_true")
    parser.add_argument("--refresh-leaderboard", action="store_true")
    parser.add_argument("--leaderboard", default="leaderboard.md")
    parser.add_argument("--model-top-k", type=int, default=200, help="模型级榜单展示条数（传给 refresh_leaderboard）")
    parser.add_argument("--model-output-json", default="leaderboard_models.json", help="模型级榜单 JSON 输出路径")
    parser.add_argument(
        "--include-pareto",
        action="store_true",
        help="刷新榜单时包含 pareto_front.jsonl 候选",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))
    if not isinstance(base_cfg, dict):
        raise RuntimeError("Invalid base config.")

    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    for seed in seeds:
        run_name = f"{args.prefix}_{seed:02d}"
        ret = run_round(
            base_cfg=base_cfg,
            run_name=run_name,
            seed=seed,
            time_budget_hours=args.time_budget_hours,
            use_tmp=not args.keep_temp_config,
        )
        if ret != 0:
            raise SystemExit(ret)
        if args.refresh_leaderboard:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/refresh_leaderboard.py",
                    "--roots",
                    "outputs",
                    "--prefix",
                    args.prefix,
                    "--output",
                    args.leaderboard,
                    "--model-top-k",
                    str(args.model_top_k),
                    "--model-output-json",
                    args.model_output_json,
                    *(["--include-pareto"] if args.include_pareto else []),
                ],
                check=True,
            )

    if not args.refresh_leaderboard:
        subprocess.run(
            [
                sys.executable,
                "scripts/refresh_leaderboard.py",
                "--roots",
                "outputs",
                "--prefix",
                args.prefix,
                "--output",
                args.leaderboard,
                "--model-top-k",
                str(args.model_top_k),
                "--model-output-json",
                args.model_output_json,
                *(["--include-pareto"] if args.include_pareto else []),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
