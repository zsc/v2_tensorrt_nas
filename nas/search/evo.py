from __future__ import annotations

import argparse
import copy
import json
import random
import time
from typing import Any
from typing import Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim

from nas.latency.oracle import LatencyOracle
from nas.search.evaluate import L0EvalConfig, evaluate_l0
from nas.search.nsga2 import assign_rank_and_crowding
from nas.spaces.cifar_space import CifarSearchSpace, OP_IDS_ALL, OP_IDS_NO_SKIP
from nas.spaces.encoding import (
    ArchEncoding,
    BlockToken,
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


def _objectives(metrics: dict[str, float]) -> list[float]:
    acc_mean = float(metrics["acc_mean"])
    acc_min = float(metrics["acc_min"])
    lat = float(metrics["latency_pred_ms"])
    return [-acc_mean, -acc_min, lat]


def _l1_candidate_indices(
    scores: list[dict[str, float]],
    top_k: int,
) -> list[int]:
    if top_k <= 0:
        return []
    k = min(top_k, len(scores))
    idxs = sorted(range(len(scores)), key=lambda i: (-float(scores[i]["acc_mean"]), float(scores[i]["latency_pred_ms"])))
    return idxs[:k]


def _evaluate_one_l1(
    *,
    enc: ArchEncoding,
    model: torch.nn.Module,
    loaders: dict[str, Any],
    device: torch.device,
    l0_metrics: dict[str, float],
    cfg: L1EvalConfig,
) -> dict[str, float]:
    if cfg.updates <= 0:
        out = dict(l0_metrics)
        out["acc_source"] = out.get("acc_source", "l0")
        return out

    worker = copy.deepcopy(model).to(device)
    worker.eval()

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
    for step in range(cfg.updates):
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
    l1_metrics["latency_pred_ms"] = float(l0_metrics["latency_pred_ms"])
    l1_metrics["acc_source"] = "l1"
    l1_metrics["acc_mean_l0"] = float(l0_metrics["acc_mean"])
    l1_metrics["acc_min_l0"] = float(l0_metrics["acc_min"])
    l1_metrics["acc_mean_l1"] = float(l1_metrics["acc_mean"])
    l1_metrics["acc_min_l1"] = float(l1_metrics["acc_min"])
    return l1_metrics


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
    metrics["latency_pred_ms"] = float(oracle.predict_encoding_ms(enc))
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
        top_k=int(l1_cfg_raw.get("top_k", 0)),
        interval=max(1, int(l1_cfg_raw.get("interval", 1))),
        updates=int(l1_cfg_raw.get("updates", 0)),
        bn_calib_batches=int(l1_cfg_raw.get("bn_calib_batches", 2)),
        val_batches=int(l1_cfg_raw.get("val_batches", 4)),
        lr=float(l1_cfg_raw.get("lr", 0.01)),
        momentum=float(l1_cfg_raw.get("momentum", 0.9)),
        weight_decay=float(l1_cfg_raw.get("weight_decay", 0.0005)),
    )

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
    oracle = LatencyOracle.from_files(
        macro=macro,
        lut_csv=str(lat_cfg.get("lut_csv", str(run_paths.run_dir / "latency_lut.csv"))),
        predictor_pt=str(lat_cfg.get("predictor_pt", str(run_paths.run_dir / "latency_predictor.pt"))),
        device=device,
    )

    jsonl = JsonlLogger(run_paths.run_dir / "evo_log.jsonl")
    pareto_log = JsonlLogger(run_paths.run_dir / "pareto_front.jsonl")
    time_budget_hours = float(search_cfg.get("time_budget_hours", float("inf")))
    budget_seconds = time_budget_hours * 3600.0
    start = time.time()

    eval_cfg = L0EvalConfig(bn_calib_batches=bn_calib_batches, val_batches=val_batches)
    cache_l0: dict[str, dict[str, float]] = {}
    cache_l1: dict[str, dict[str, float]] = {}

    population = [space.random_encoding(rng) for _ in range(pop_size)]
    population = _dedup_archs(population)
    while len(population) < pop_size:
        population.append(space.random_encoding(rng))

    scores: list[dict[str, float]] = [
        _evaluate_one(enc=enc, model=model, loaders=loaders, oracle=oracle, device=device, cfg=eval_cfg, cache=cache_l0)
        for enc in population
    ]
    if l1_cfg.enabled and l1_cfg.updates > 0 and l1_cfg.top_k > 0:
        l1_indices = _l1_candidate_indices(scores, l1_cfg.top_k)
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

    objectives = [_objectives(m) for m in scores]
    ranks = assign_rank_and_crowding(objectives)

    front = _update_pareto_log(
        pareto_front_logger=pareto_log,
        population=population,
        scores=scores,
        objective_values=objectives,
    )

    eval_count = len(cache_l0) + len(cache_l1)
    log_kv(
        generation=0,
        population=pop_size,
        evaluations=eval_count,
        front=len(front),
        l1_candidates=sum(1 for s in scores if s.get("acc_source") == "l1"),
    )
    jsonl.write({"generation": 0, "front_size": len(front), "evaluations": eval_count})

    if front:
        best_idx = front[0]
    else:
        best_idx = 0
    best_arch = population[best_idx]
    best_metrics = scores[best_idx]

    for generation in range(1, max_generations + 1):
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
            if sig in cache_l1:
                all_scores_used[i] = cache_l1[sig]

        if l1_cfg.enabled and l1_cfg.updates > 0 and generation % l1_cfg.interval == 0 and l1_cfg.top_k > 0:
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

        eval_count = len(cache_l0) + len(cache_l1)
        if generation % log_every == 0 or generation == 1:
            log_kv(
                generation=generation,
                best_acc_mean=float(best_metrics["acc_mean"]),
                best_acc_min=float(best_metrics["acc_min"]),
                best_latency=float(best_metrics["latency_pred_ms"]),
                evaluations=eval_count,
                pareto_size=len(front),
                l1_candidates=sum(1 for s in scores if s.get("acc_source") == "l1"),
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

        if time.time() - start > budget_seconds:
            break

    final_obj = {
        "acc_mean": float(best_metrics["acc_mean"]),
        "acc_min": float(best_metrics["acc_min"]),
        "latency_ms": float(best_metrics["latency_pred_ms"]),
    }
    best_payload = {
        "arch": encoding_to_dict(best_arch),
        "metrics": best_metrics,
        "objectives": final_obj,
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
