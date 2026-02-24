from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def export_onnx_classification(
    *,
    model: nn.Module,
    onnx_path: str | Path,
    input_shape: tuple[int, int, int, int] = (1, 3, 32, 32),
    opset: int = 18,
) -> Path:
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.zeros(input_shape, dtype=torch.float32, device=device)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=int(opset),
        do_constant_folding=True,
        dynamic_axes=None,
    )

    if was_training:
        model.train()
    return onnx_path
