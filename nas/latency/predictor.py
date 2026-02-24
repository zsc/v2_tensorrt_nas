from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from nas.latency.feature import FEATURE_NAMES


class LatencyMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, depth: int = 3) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >=2")
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(depth - 1):
            layers.append(nn.Linear(cur, hidden))
            layers.append(nn.ReLU(inplace=True))
            cur = hidden
        layers.append(nn.Linear(cur, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass(frozen=True)
class PredictorBundle:
    model: LatencyMLP
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def to(self, device: torch.device) -> "PredictorBundle":
        self.model.to(device)
        return self

    @torch.no_grad()
    def predict_log_ms(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        return self.model(x)

    @torch.no_grad()
    def predict_ms(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.predict_log_ms(x))


def save_predictor(bundle: PredictorBundle, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "feature_names": list(bundle.feature_names),
            "state_dict": bundle.model.state_dict(),
            "in_dim": len(bundle.feature_names),
        },
        path,
    )


def load_predictor(path: str | Path, device: torch.device | None = None) -> PredictorBundle:
    device = device or torch.device("cpu")
    ckpt: dict[str, Any] = torch.load(path, map_location=device)
    feature_names = tuple(str(x) for x in ckpt["feature_names"])
    model = LatencyMLP(in_dim=int(ckpt["in_dim"]))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    return PredictorBundle(model=model, feature_names=feature_names)

