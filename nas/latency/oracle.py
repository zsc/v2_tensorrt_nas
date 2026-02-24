from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nas.latency.feature import BlockParams, features_from_params
from nas.latency.lut_store import LutRow, load_rows_csv
from nas.latency.predictor import PredictorBundle, load_predictor
from nas.spaces.encoding import ArchEncoding, MacroSpec


def _conv_out_dim(in_dim: int, k: int, stride: int, pad: int) -> int:
    return (in_dim + 2 * pad - k) // stride + 1


def _stage_in_hw(macro: MacroSpec) -> list[int]:
    hw = 32
    in_list: list[int] = []
    for s in range(len(macro.stage_blocks)):
        in_list.append(hw)
        if macro.stage_downsample[s]:
            hw = hw // 2
    return in_list


def _op_params(op_id: int, se: int) -> tuple[str, int, int, int]:
    if op_id == 1:
        return "conv", 3, 1, 0
    if op_id == 2:
        return "conv", 5, 1, 0
    k = 3 if op_id in {3, 4, 5} else 5
    exp = {3: 2, 4: 4, 5: 6, 6: 2, 7: 4, 8: 6}[op_id]
    return "mbconv", k, exp, int(se)


def _block_proxy_latency_ms(*, kind: str, cin: int, cout: int, h: int, w: int, k: int, stride: int, exp: int, se: int) -> float:
    pad = k // 2
    oh = _conv_out_dim(h, k, stride, pad)
    ow = _conv_out_dim(w, k, stride, pad)
    if kind == "conv":
        flops = float(cin) * float(cout) * float(k * k) * float(oh * ow)
    else:
        mid = float(cin) * float(exp)
        flops = 0.0
        flops += float(cin) * mid * float(h * w)  # expand 1x1
        flops += mid * float(k * k) * float(oh * ow)  # depthwise
        flops += mid * float(cout) * float(oh * ow)  # project 1x1
        if int(se) == 1:
            hidden = max(1.0, mid / 4.0)
            flops += mid * hidden + hidden * mid
    # Rough scaling: assume ~1e12 ops/s effective => flops/1e12 seconds
    return float(flops / 1e12 * 1e3)


@dataclass
class LatencyOracle:
    macro: MacroSpec
    dtype: str = "fp16"
    lut: dict[tuple[Any, ...], float] | None = None
    predictor: PredictorBundle | None = None

    @classmethod
    def from_files(
        cls,
        *,
        macro: MacroSpec,
        lut_csv: str | Path | None,
        predictor_pt: str | Path | None,
        device: torch.device | None = None,
        dtype: str = "fp16",
    ) -> "LatencyOracle":
        lut: dict[tuple[Any, ...], float] = {}
        if lut_csv is not None and Path(lut_csv).exists():
            for r in load_rows_csv(lut_csv):
                lut[r.key()] = float(r.latency_ms_mean)

        pred: PredictorBundle | None = None
        if predictor_pt is not None and Path(predictor_pt).exists():
            pred = load_predictor(predictor_pt, device=device or torch.device("cpu"))
        return cls(macro=macro, dtype=dtype, lut=lut, predictor=pred)

    def _predict_block_ms(
        self,
        *,
        kind: str,
        op_id: int,
        cin: int,
        cout: int,
        h: int,
        w: int,
        k: int,
        stride: int,
        exp: int,
        se: int,
    ) -> float:
        key = (kind, int(op_id), int(cin), int(cout), int(h), int(w), int(k), int(stride), int(exp), int(se), str(self.dtype))
        if self.lut is not None and key in self.lut:
            return float(self.lut[key])

        if self.predictor is not None:
            p = BlockParams(op_id=op_id, cin=cin, cout=cout, h=h, w=w, k=k, stride=stride, exp=exp, se=se, dtype=self.dtype)
            feat = features_from_params(p)
            x = torch.tensor(feat[None, :], dtype=torch.float32, device=next(self.predictor.model.parameters()).device)
            ms = float(self.predictor.predict_ms(x).item())
            if math.isfinite(ms) and ms > 0:
                return ms

        return _block_proxy_latency_ms(kind=kind, cin=cin, cout=cout, h=h, w=w, k=k, stride=stride, exp=exp, se=se)

    def predict_encoding_ms(self, enc: ArchEncoding) -> float:
        if enc.macro != self.macro:
            raise ValueError("Encoding macro mismatch.")
        blocks_by_pos = {(t.stage_index, t.block_index): t for t in enc.blocks}
        stage_outs = [t.out_channels for t in enc.stage_widths]
        stage_in = _stage_in_hw(self.macro)

        total = 0.0
        for s in range(len(self.macro.stage_blocks)):
            for b in range(self.macro.stage_blocks[s]):
                tok = blocks_by_pos[(s, b)]
                op_id = int(tok.op_id)
                if op_id == 0:
                    continue
                stride = 2 if (self.macro.stage_downsample[s] and b == 0) else 1
                block_in_hw = stage_in[s] if b == 0 else (stage_in[s] // 2 if self.macro.stage_downsample[s] else stage_in[s])
                h = w = int(block_in_hw)

                cout = int(stage_outs[s])
                if s == 0 and b == 0:
                    cin = int(self.macro.stem_out)
                elif b == 0:
                    cin = int(stage_outs[s - 1])
                else:
                    cin = int(cout)

                kind, k, exp, se = _op_params(op_id, tok.se)
                ms = self._predict_block_ms(kind=kind, op_id=op_id, cin=cin, cout=cout, h=h, w=w, k=k, stride=stride, exp=exp, se=se)
                total += float(ms)
        return float(total)

