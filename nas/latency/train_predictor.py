from __future__ import annotations

import argparse
import math
import random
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


@torch.no_grad()
def _mape(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    denom = torch.clamp(y_true.abs(), min=1e-6)
    return float(((y_true - y_pred).abs() / denom).mean().item())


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

    rows = load_rows_csv(lut_csv)
    if len(rows) < 5:
        raise RuntimeError(f"Not enough LUT rows to train predictor: {len(rows)} (need >=5). Build LUT first: {lut_csv}")

    device = torch.device(str(get(cfg, "device", "cuda" if torch.cuda.is_available() else "cpu")))
    x, y = _to_tensor(rows, device=device)

    n = x.shape[0]
    idx = list(range(n))
    rng.shuffle(idx)
    split = int(0.8 * n)
    train_idx = torch.tensor(idx[:split], dtype=torch.long, device=device)
    test_idx = torch.tensor(idx[split:], dtype=torch.long, device=device)

    x_tr, y_tr = x[train_idx], y[train_idx]
    x_te, y_te = x[test_idx], y[test_idx]

    model = LatencyMLP(in_dim=len(FEATURE_NAMES), hidden=64, depth=3).to(device)
    opt = optim.Adam(model.parameters(), lr=float(lat_cfg.get("predictor_lr", 1e-2)))
    loss_fn = nn.MSELoss()
    epochs = int(lat_cfg.get("predictor_epochs", 300))

    for epoch in range(1, epochs + 1):
        model.train()
        pred = model(x_tr)
        loss = loss_fn(pred, y_tr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if epoch % 50 == 0 or epoch == 1 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                te_pred = model(x_te)
                te_loss = float(loss_fn(te_pred, y_te).item())
                mape = _mape(y_te.exp(), te_pred.exp())
            log_kv(epoch=epoch, train_loss=float(loss.item()), test_loss=te_loss, test_mape=mape)

    bundle = PredictorBundle(model=model, feature_names=FEATURE_NAMES)
    save_predictor(bundle, predictor_pt)
    log_kv(predictor_pt=predictor_pt)


if __name__ == "__main__":
    main()

