from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import random
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from nas.latency.feature import BlockParams, FEATURE_NAMES, features_from_params
from nas.latency.lut_store import load_rows_csv
from nas.latency.predictor import LatencyMLP, PredictorBundle, save_predictor
from nas.utils.config import get, load_config, resolve_run_paths
from nas.utils.logging import log_kv
from nas.utils.seed import set_seed


@dataclass(frozen=True)
class PredictorTrainResult:
    predictor_pt: str
    train_loss: float
    test_mape: float
    test_samples: int
    train_samples: int


def _to_tensor(rows, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[np.ndarray] = []
    ys: list[float] = []
    for r in rows:
        p = BlockParams(
            op_id=r.op_id,
            cin=r.cin,
            cout=r.cout,
            h=r.h,
            w=r.w,
            k=r.k,
            stride=r.stride,
            exp=r.exp,
            se=r.se,
            dtype=r.dtype,
        )
        xs.append(features_from_params(p))
        ys.append(math.log(max(1e-9, float(r.latency_ms_mean))))
    x = torch.tensor(np.stack(xs, axis=0), dtype=torch.float32, device=device)
    y = torch.tensor(np.array(ys, dtype=np.float32), dtype=torch.float32, device=device)
    return x, y


def _split_by_unseen_channels(rows, rng: random.Random, test_ratio: float = 0.2) -> tuple[list[int], list[int]]:
    if not rows:
        return [], []
    group_map: dict[tuple[int, int, int, int, int], list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        key = (int(r.cin), int(r.cout), int(r.k), int(r.stride), int(r.exp))
        group_map[key].append(i)

    keys = list(group_map.keys())
    if len(keys) <= 1:
        n_train = int(len(rows) * (1.0 - test_ratio))
        return list(range(0, n_train)), list(range(n_train, len(rows)))

    keys_sorted = sorted(keys)
    rng.shuffle(keys_sorted)
    n_test_groups = max(1, int(len(keys_sorted) * test_ratio))
    n_test_groups = min(len(keys_sorted), n_test_groups)
    test_keys = set(keys_sorted[:n_test_groups])

    test_idx: list[int] = []
    train_idx: list[int] = []
    for k, idxs in group_map.items():
        if k in test_keys:
            test_idx.extend(idxs)
        else:
            train_idx.extend(idxs)

    if not test_idx:
        split = max(1, int(len(rows) * (1.0 - test_ratio)))
        train_idx = list(range(0, split))
        test_idx = list(range(split, len(rows)))
    return train_idx, test_idx


@torch.no_grad()
def _mape(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    denom = torch.clamp(y_true.abs(), min=1e-6)
    return float(((y_true - y_pred).abs() / denom).mean().item())


def train_predictor(
    *,
    lut_csv: str,
    predictor_pt: str,
    rng: random.Random,
    device: torch.device,
    predictor_lr: float = 1e-2,
    predictor_epochs: int = 300,
    min_rows: int = 5,
    test_ratio: float = 0.2,
    log: bool = True,
) -> PredictorTrainResult:
    rows = load_rows_csv(lut_csv)
    if len(rows) < min_rows:
        raise RuntimeError(f"Not enough LUT rows to train predictor: {len(rows)} (need >= {min_rows}). Build LUT first: {lut_csv}")

    x, y = _to_tensor(rows, device=device)
    n = x.shape[0]
    if n < min_rows:
        raise RuntimeError(f"Not enough LUT rows to train predictor: {n} (need >= {min_rows}).")

    idx_train, idx_test = _split_by_unseen_channels(rows, rng, test_ratio=test_ratio)
    if len(idx_train) == 0 or len(idx_test) == 0:
        split = int(max(1, n * (1.0 - test_ratio)))
        split = min(max(1, split), n - 1)
        idx_train = list(range(0, split))
        idx_test = list(range(split, n))

    train_idx = torch.tensor(idx_train, dtype=torch.long, device=device)
    test_idx = torch.tensor(idx_test, dtype=torch.long, device=device)

    x_tr, y_tr = x[train_idx], y[train_idx]
    x_te, y_te = x[test_idx], y[test_idx]

    model = LatencyMLP(in_dim=len(FEATURE_NAMES), hidden=64, depth=3).to(device)
    opt = optim.Adam(model.parameters(), lr=float(predictor_lr))
    loss_fn = nn.MSELoss()
    last_test_loss = float("inf")
    for epoch in range(1, int(predictor_epochs) + 1):
        model.train()
        pred = model(x_tr)
        loss = loss_fn(pred, y_tr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if epoch % 50 == 0 or epoch == 1 or epoch == int(predictor_epochs):
            model.eval()
            with torch.no_grad():
                te_pred = model(x_te)
                last_test_loss = float(loss_fn(te_pred, y_te).item())
                mape = _mape(y_te.exp(), te_pred.exp())
            if log:
                log_kv(epoch=epoch, train_loss=float(loss.item()), test_loss=last_test_loss, test_mape=mape)

    bundle = PredictorBundle(model=model, feature_names=FEATURE_NAMES)
    save_predictor(bundle, predictor_pt)
    if log:
        log_kv(predictor_pt=predictor_pt, train_rows=len(idx_train), test_rows=len(idx_test))

    model.eval()
    with torch.no_grad():
        test_pred = model(x_te)
        final_test_mape = _mape(y_te.exp(), test_pred.exp())

    return PredictorTrainResult(
        predictor_pt=str(predictor_pt),
        train_loss=float(last_test_loss),
        test_mape=float(final_test_mape),
        test_samples=len(idx_test),
        train_samples=len(idx_train),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(get(cfg, "seed", 0))
    set_seed(seed)
    rng = random.Random(seed)

    run_paths = resolve_run_paths(cfg)
    lat_cfg = cfg["latency"]
    lut_csv = str(lat_cfg.get("lut_csv", str(run_paths.run_dir / "latency_lut.csv")))
    predictor_pt = str(lat_cfg.get("predictor_pt", str(run_paths.run_dir / "latency_predictor.pt")))

    device = torch.device(str(get(cfg, "device", "cuda" if torch.cuda.is_available() else "cpu")))
    result = train_predictor(
        lut_csv=lut_csv,
        predictor_pt=predictor_pt,
        rng=rng,
        device=device,
        predictor_lr=float(lat_cfg.get("predictor_lr", 1e-2)),
        predictor_epochs=int(lat_cfg.get("predictor_epochs", 300)),
    )
    log_kv(
        predictor_pt=result.predictor_pt,
        train_rows=result.train_samples,
        test_rows=result.test_samples,
        final_test_mape=result.test_mape,
    )


if __name__ == "__main__":
    main()
