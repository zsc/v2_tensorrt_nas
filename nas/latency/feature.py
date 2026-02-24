from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


FEATURE_NAMES = (
    "op0",
    "op1",
    "op2",
    "op3",
    "op4",
    "op5",
    "op6",
    "op7",
    "op8",
    "log_cin",
    "log_cout",
    "log_hw",
    "log_k",
    "stride",
    "log_exp",
    "se",
    "is_fp16",
)


@dataclass(frozen=True)
class BlockParams:
    op_id: int
    cin: int
    cout: int
    h: int
    w: int
    k: int
    stride: int
    exp: int
    se: int
    dtype: str  # "fp16" | "fp32"


def features_from_params(p: BlockParams) -> np.ndarray:
    onehot = np.zeros(9, dtype=np.float32)
    if 0 <= int(p.op_id) <= 8:
        onehot[int(p.op_id)] = 1.0
    log_cin = math.log(float(max(1, int(p.cin))))
    log_cout = math.log(float(max(1, int(p.cout))))
    log_hw = math.log(float(max(1, int(p.h) * int(p.w))))
    log_k = math.log(float(max(1, int(p.k))))
    stride = float(int(p.stride))
    log_exp = math.log(float(max(1, int(p.exp))))
    se = float(int(p.se))
    is_fp16 = 1.0 if str(p.dtype).lower() == "fp16" else 0.0
    tail = np.array([log_cin, log_cout, log_hw, log_k, stride, log_exp, se, is_fp16], dtype=np.float32)
    return np.concatenate([onehot, tail], axis=0)

