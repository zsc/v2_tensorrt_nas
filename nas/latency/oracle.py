from __future__ import annotations

import math
from dataclasses import dataclass, field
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


def _clamp_float(value: float | None, low: float, high: float, default: float) -> float:
    if value is None:
        return default
    v = float(value)
    return float(min(high, max(low, v)))


def _default_context_weights() -> dict[str, float]:
    return {
        "source": 1.8,
        "dtype": 1.2,
        "fp16": 1.2,
        "dataset": 1.0,
        "warmup": 0.9,
        "measure": 0.9,
        "ws": 0.8,
        "run": 0.05,
        "runs": 0.05,
        "seed": 0.05,
        "measure_iters": 0.0,
        "warmup_iters": 0.0,
    }


@dataclass
class BlockLatencyMeta:
    rows_total: int
    rows_selected: int
    rows_used: int
    noisy_rows: int
    max_noise_ratio: float
    mean_noise_ratio: float
    context_score: float
    fallback_used: bool
    has_std_missing: bool
    warn_rows: int = 0
    reject_rows: int = 0
    warn_threshold: float = 0.0
    reject_threshold: float = 0.0


@dataclass
class EncodingLatencyMeta:
    block_count: int
    blocks_noisy: int
    max_block_noise_ratio: float
    mean_block_noise_ratio: float
    noisy_block_fraction: float
    fallback_rows: int
    has_noisy: bool
    has_std_missing: bool
    warn_rows: int = 0
    reject_rows: int = 0


@dataclass
class LatencyOracle:
    macro: MacroSpec
    dtype: str = "fp16"
    context: str = ""
    predictor_pt: str | None = None
    lut: dict[tuple[Any, ...], list[LutRow]] | None = None
    predictor: PredictorBundle | None = None
    measured_latencies: dict[str, float] | None = None
    context_weights: dict[str, float] = field(default_factory=_default_context_weights)
    context_match_threshold: float = 0.7
    context_top_k: int = 16
    warn_noise_ratio: float = 0.12
    reject_noise_ratio: float = 0.30
    noise_alpha: float = 1.2
    _default_std_ratio: float = 0.2

    @classmethod
    def from_files(
        cls,
        *,
        macro: MacroSpec,
        lut_csv: str | Path | None,
        predictor_pt: str | Path | None,
        device: torch.device | None = None,
        dtype: str = "fp16",
        context: str = "",
        context_weights: dict[str, float] | None = None,
        context_match_threshold: float | None = None,
        context_top_k: int | None = None,
        warn_noise_ratio: float | None = None,
        reject_noise_ratio: float | None = None,
        noise_alpha: float | None = None,
    ) -> "LatencyOracle":
        lut: dict[tuple[Any, ...], list[LutRow]] = {}
        if lut_csv is not None and Path(lut_csv).exists():
            for r in load_rows_csv(lut_csv):
                lut.setdefault(r.key(), []).append(r)

        pred: PredictorBundle | None = None
        if predictor_pt is not None and Path(predictor_pt).exists():
            pred = load_predictor(predictor_pt, device=device or torch.device("cpu"))
        oracle = cls(
            macro=macro,
            dtype=dtype,
            context=str(context),
            predictor_pt=str(predictor_pt) if predictor_pt is not None else None,
            lut=lut,
            predictor=pred,
            measured_latencies={},
            context_weights={**_default_context_weights(), **(context_weights or {})},
            context_match_threshold=_clamp_float(context_match_threshold, 0.0, 1.0, 0.7),
            context_top_k=max(1, int(context_top_k or 16)),
            warn_noise_ratio=max(1e-6, float(warn_noise_ratio or 0.12)),
            reject_noise_ratio=max(float(warn_noise_ratio or 0.12), float(reject_noise_ratio or 0.30)),
            noise_alpha=max(0.0, float(noise_alpha or 1.2)),
        )
        oracle._default_std_ratio = oracle._estimate_default_std_ratio()
        return oracle

    def reload_predictor(self, *, predictor_pt: str | None, device: torch.device | None = None) -> None:
        if predictor_pt is None:
            self.predictor = None
            self.predictor_pt = None
            return
        path = Path(predictor_pt)
        if not path.exists():
            self.predictor = None
            self.predictor_pt = str(predictor_pt)
            return
        self.predictor = load_predictor(path, device=device or torch.device("cpu"))
        self.predictor_pt = str(path)

    def _estimate_default_std_ratio(self) -> float:
        if not self.lut:
            return 0.2
        ratios: list[float] = []
        for rows in self.lut.values():
            for row in rows:
                mean = abs(float(row.latency_ms_mean))
                std = float(row.latency_ms_std)
                if mean <= 0 or not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
                    continue
                ratios.append(std / mean)
        if not ratios:
            return 0.2
        arr = np.array(ratios, dtype=np.float32)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return 0.2
        return float(np.clip(np.nanmedian(arr), 1e-6, 1.0))

    @staticmethod
    def _parse_context(context: str | None) -> dict[str, str]:
        if not context:
            return {}
        out: dict[str, str] = {}
        for item in str(context).split("|"):
            if "=" not in item:
                continue
            key, value = item.split("=", 1)
            key = key.strip().lower()
            if key:
                out[key] = value.strip().lower()
        return out

    @staticmethod
    def _context_score(target: dict[str, str], row_context: str, weights: dict[str, float]) -> float:
        if not target:
            return 0.0
        row = LatencyOracle._parse_context(row_context)
        if not row:
            return 0.0

        matched = 0.0
        total = 0.0
        for k, v in target.items():
            w = float(weights.get(k, 1.0))
            if w <= 0:
                continue
            total += w
            if row.get(k) == v:
                matched += w
        if not math.isfinite(total) or total <= 0:
            return 0.0
        return matched / total

    @staticmethod
    def _dedup_context_rows(rows: list[LutRow]) -> list[LutRow]:
        deduped: list[LutRow] = []
        seen: set[tuple[Any, ...]] = set()
        for r in rows:
            sid = str(r.sample_id).strip()
            if sid:
                key = ("sample", str(r.context).strip(), sid)
            else:
                key = (
                    str(r.context).strip(),
                    str(r.kind),
                    int(r.op_id),
                    int(r.cin),
                    int(r.cout),
                    int(r.h),
                    int(r.w),
                    int(r.k),
                    int(r.stride),
                    int(r.exp),
                    int(r.se),
                    str(r.dtype),
                    float(r.latency_ms_mean),
                    float(r.latency_ms_std),
                    int(r.sample_count),
                )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(r)
        return deduped

    def _select_context_rows(self, rows: list[LutRow]) -> tuple[list[LutRow], float, bool]:
        if not rows:
            return [], 0.0, False

        rows = self._dedup_context_rows(rows)
        if not rows:
            return [], 0.0, False

        if not self.context:
            return rows, 1.0, False
        context_map = self._parse_context(self.context)
        if not context_map:
            return rows, 1.0, False

        scored = [(r, self._context_score(context_map, str(r.context), self.context_weights),) for r in rows]
        scored.sort(
            key=lambda item: (
                float(item[1]),
                float(item[0].sample_count),
                -float(item[0].latency_ms_std),
            ),
            reverse=True,
        )

        if not scored:
            return rows, 0.0, False

        best_score = float(scored[0][1])
        if best_score <= 0.0:
            return rows, 0.0, False

        qualified = [r for r, s in scored if float(s) >= float(self.context_match_threshold)]
        if qualified:
            return qualified[: self.context_top_k], best_score, False

        # 没有达到阈值则回退到所有可用上下文，避免因覆盖偏差导致无解
        return [r for r, _ in scored[: self.context_top_k]], best_score, True

    def _predict_block_ms_from_rows(self, rows: list[LutRow]) -> tuple[float, BlockLatencyMeta]:
        selected_rows, context_score, fallback_context = self._select_context_rows(rows)
        rows_total = len(rows)
        rows_selected = len(selected_rows)
        if not selected_rows:
            return float("nan"), BlockLatencyMeta(
                rows_total=rows_total,
                rows_selected=rows_selected,
                rows_used=0,
                noisy_rows=0,
                max_noise_ratio=0.0,
                mean_noise_ratio=0.0,
                context_score=0.0,
                fallback_used=fallback_context,
                has_std_missing=False,
                warn_rows=0,
                reject_rows=0,
                warn_threshold=float(self.warn_noise_ratio),
                reject_threshold=float(self.reject_noise_ratio),
            )

        vals: list[float] = []
        wts: list[float] = []
        noisy_rows = 0
        max_noise_ratio = 0.0
        mean_noise_ratio = 0.0
        has_std_missing = False

        reject_count = 0
        warn_count = 0
        final_rows = []
        for r in selected_rows:
            mean = float(r.latency_ms_mean)
            if not math.isfinite(mean):
                continue
            cnt = float(r.sample_count)
            if not math.isfinite(cnt) or cnt <= 0:
                cnt = 1.0
            std = float(r.latency_ms_std)
            if not math.isfinite(std) or std <= 0:
                # 没有 std 时用全局中位噪声率兜底，避免把异常样本直接放大
                std = max(1e-4, abs(mean) * self._default_std_ratio)
                has_std_missing = True
            if mean == 0.0:
                std_ratio = float("inf")
            else:
                std_ratio = abs(std / mean)

            # 基于噪声率做降权；高于 reject 阈值暂不纳入第一轮聚合
            if std_ratio > self.reject_noise_ratio:
                reject_count += 1
                continue

            if std_ratio > self.warn_noise_ratio:
                noisy_rows += 1
                warn_count += 1
                if self.warn_noise_ratio > 0.0:
                    penalty = (self.warn_noise_ratio / std_ratio) ** self.noise_alpha
                    std *= 1.0 / max(1e-9, penalty)

            max_noise_ratio = max(max_noise_ratio, std_ratio if math.isfinite(std_ratio) else 0.0)
            mean_noise_ratio += std_ratio if math.isfinite(std_ratio) else 0.0
            final_rows.append(r)
            vals.append(mean)
            wts.append(cnt / (std * std))

        if not final_rows:
            # 噪声剔除过多时回退到上下文筛选集，改为保守降权
            rows_to_use = selected_rows
            for r in rows_to_use:
                mean = float(r.latency_ms_mean)
                if not math.isfinite(mean):
                    continue
                cnt = float(r.sample_count)
                if not math.isfinite(cnt) or cnt <= 0:
                    cnt = 1.0
                std = float(r.latency_ms_std)
                if not math.isfinite(std) or std <= 0:
                    std = max(1e-4, abs(mean) * self._default_std_ratio)
                    has_std_missing = True
                vals.append(mean)
                wts.append(cnt / (std * std))
            fallback_context = True
            rows_used = len(vals)
            mean_noise_ratio = 0.0
        else:
            rows_used = len(final_rows)

        if len(vals) == 0:
            return float("nan"), BlockLatencyMeta(
                rows_total=rows_total,
                rows_selected=rows_selected,
                rows_used=rows_used,
                noisy_rows=noisy_rows,
                max_noise_ratio=float("inf") if noisy_rows > 0 else 0.0,
                mean_noise_ratio=float("nan") if noisy_rows > 0 else 0.0,
                context_score=float(context_score),
                fallback_used=fallback_context or (reject_count > 0),
                has_std_missing=has_std_missing,
                warn_rows=int(warn_count),
                reject_rows=int(reject_count),
                warn_threshold=float(self.warn_noise_ratio),
                reject_threshold=float(self.reject_noise_ratio),
            )

        if rows_used > 0 and mean_noise_ratio:
            mean_noise_ratio = mean_noise_ratio / max(1, rows_used)
        return self._robust_weighted_agg(vals, wts), BlockLatencyMeta(
            rows_total=rows_total,
            rows_selected=rows_selected,
            rows_used=rows_used,
            noisy_rows=noisy_rows,
            max_noise_ratio=float(max_noise_ratio),
            mean_noise_ratio=float(mean_noise_ratio),
            context_score=float(context_score),
            fallback_used=fallback_context or (reject_count > 0),
            has_std_missing=has_std_missing,
            warn_rows=int(warn_count),
            reject_rows=int(reject_count),
            warn_threshold=float(self.warn_noise_ratio),
            reject_threshold=float(self.reject_noise_ratio),
        )

    @staticmethod
    def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
        order = np.argsort(values)
        values = values[order]
        weights = weights[order]
        weights = np.maximum(weights, 1e-9)
        cumulative = np.cumsum(weights)
        target = float(q) * cumulative[-1]
        return float(np.interp(target, cumulative, values))

    @staticmethod
    def _robust_weighted_agg(values: list[float], weights: list[float]) -> float:
        if len(values) == 0:
            raise ValueError("No values for weighted aggregate.")
        arr = np.array(values, dtype=np.float32)
        w = np.array(weights, dtype=np.float32)
        if arr.size <= 2:
            total_w = float(np.sum(w))
            if total_w <= 0:
                return float(np.mean(arr))
            return float(np.sum(arr * w) / total_w)

        med = LatencyOracle._weighted_quantile(arr, w, 0.5)
        dev = np.abs(arr - med)
        mad = float(np.median(dev))
        if not math.isfinite(mad) or mad <= 0:
            total_w = float(np.sum(w))
            if total_w <= 0:
                return float(np.median(arr))
            return float(np.sum(arr * w) / total_w)

        kept = dev <= (3.0 * mad)
        if not bool(np.any(kept)):
            total_w = float(np.sum(w))
            if total_w <= 0:
                return float(np.median(arr))
            return float(np.sum(arr * w) / total_w)
        arr = arr[kept]
        w = w[kept]
        total_w = float(np.sum(w))
        if total_w <= 0:
            return float(np.median(arr))
        return float(np.sum(arr * w) / total_w)

    @staticmethod
    def _encoding_signature(enc: ArchEncoding) -> str:
        widths = tuple((w.stage_index, float(w.width_mult), int(w.out_channels)) for w in enc.stage_widths)
        blocks = tuple((t.stage_index, t.block_index, int(t.op_id), int(t.se)) for t in enc.blocks)
        return str((widths, blocks))

    def get_measured_latencies(self) -> dict[str, float]:
        return dict(self.measured_latencies or {})

    def set_measured_latencies(self, values: dict[str, Any]) -> None:
        self.measured_latencies = {
            str(k): float(v)
            for k, v in values.items()
            if isinstance(k, (str, bytes)) and isinstance(v, (int, float))
        }

    def register_arch_latency(self, *, enc: ArchEncoding, latency_ms: float) -> None:
        if self.measured_latencies is None:
            self.measured_latencies = {}
        self.measured_latencies[self._encoding_signature(enc)] = float(latency_ms)

    def iter_block_ms_specs(self, enc: ArchEncoding) -> list[tuple[str, int, int, int, int, int, int, int, int, int, float]]:
        if enc.macro != self.macro:
            raise ValueError("Encoding macro mismatch.")
        blocks_by_pos = {(t.stage_index, t.block_index): t for t in enc.blocks}
        stage_outs = [t.out_channels for t in enc.stage_widths]
        stage_in = _stage_in_hw(self.macro)
        specs: list[tuple[str, int, int, int, int, int, int, int, int, int, float]] = []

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
                ms = self._predict_block_ms(
                    kind=kind,
                    op_id=op_id,
                    cin=cin,
                    cout=cout,
                    h=h,
                    w=w,
                    k=k,
                    stride=stride,
                    exp=exp,
                    se=se,
                )
                specs.append((kind, op_id, cin, cout, h, w, k, stride, exp, int(se), ms))
        return specs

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
            row_ms, _ = self._predict_block_ms_from_rows(self.lut[key])
            if math.isfinite(row_ms):
                return float(row_ms)

        if self.predictor is not None:
            p = BlockParams(op_id=op_id, cin=cin, cout=cout, h=h, w=w, k=k, stride=stride, exp=exp, se=se, dtype=self.dtype)
            feat = features_from_params(p)
            x = torch.tensor(feat[None, :], dtype=torch.float32, device=next(self.predictor.model.parameters()).device)
            ms = float(self.predictor.predict_ms(x).item())
            if math.isfinite(ms) and ms > 0:
                return ms

        return _block_proxy_latency_ms(kind=kind, cin=cin, cout=cout, h=h, w=w, k=k, stride=stride, exp=exp, se=se)

    def _predict_block_ms_with_meta(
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
    ) -> tuple[float, BlockLatencyMeta]:
        key = (kind, int(op_id), int(cin), int(cout), int(h), int(w), int(k), int(stride), int(exp), int(se), str(self.dtype))

        if self.lut is not None and key in self.lut:
            row_ms, meta = self._predict_block_ms_from_rows(self.lut[key])
            if math.isfinite(row_ms):
                return float(row_ms), meta

        if self.predictor is not None:
            p = BlockParams(op_id=op_id, cin=cin, cout=cout, h=h, w=w, k=k, stride=stride, exp=exp, se=se, dtype=self.dtype)
            feat = features_from_params(p)
            x = torch.tensor(feat[None, :], dtype=torch.float32, device=next(self.predictor.model.parameters()).device)
            ms = float(self.predictor.predict_ms(x).item())
            if math.isfinite(ms) and ms > 0:
                return ms, BlockLatencyMeta(
                    rows_total=0,
                    rows_selected=0,
                    rows_used=0,
                    noisy_rows=0,
                    max_noise_ratio=0.0,
                    mean_noise_ratio=0.0,
                    context_score=0.0,
                    fallback_used=True,
                    has_std_missing=False,
                    warn_rows=0,
                    reject_rows=0,
                    warn_threshold=float(self.warn_noise_ratio),
                    reject_threshold=float(self.reject_noise_ratio),
                )

        return _block_proxy_latency_ms(
            kind=kind,
            cin=cin,
            cout=cout,
            h=h,
            w=w,
            k=k,
            stride=stride,
            exp=exp,
            se=se,
        ), BlockLatencyMeta(
            rows_total=0,
            rows_selected=0,
            rows_used=0,
            noisy_rows=0,
            max_noise_ratio=0.0,
            mean_noise_ratio=0.0,
            context_score=0.0,
            fallback_used=True,
            has_std_missing=False,
            warn_rows=0,
            reject_rows=0,
            warn_threshold=float(self.warn_noise_ratio),
            reject_threshold=float(self.reject_noise_ratio),
        )

    def predict_encoding_ms_with_meta(self, enc: ArchEncoding) -> tuple[float, EncodingLatencyMeta]:
        if enc.macro != self.macro:
            raise ValueError("Encoding macro mismatch.")
        if self.measured_latencies is not None:
            sig = self._encoding_signature(enc)
            if sig in self.measured_latencies:
                specs = self.iter_block_ms_specs(enc)
                return float(self.measured_latencies[sig]), EncodingLatencyMeta(
                    block_count=len(specs),
                    blocks_noisy=0,
                    max_block_noise_ratio=0.0,
                    mean_block_noise_ratio=0.0,
                    noisy_block_fraction=0.0,
                    fallback_rows=0,
                    has_noisy=False,
                    has_std_missing=False,
                    warn_rows=0,
                    reject_rows=0,
                )
        specs = self.iter_block_ms_specs(enc)
        total = 0.0
        block_count = len(specs)
        block_noisy = 0
        block_noises: list[float] = []
        fallback_rows = 0
        warn_rows = 0
        reject_rows = 0
        has_std_missing = False
        has_noisy = False

        for (kind, op, cin, cout, h, w, k, stride, exp, se, _) in specs:
            ms, bmeta = self._predict_block_ms_with_meta(
                kind=kind,
                op_id=op,
                cin=cin,
                cout=cout,
                h=h,
                w=w,
                k=k,
                stride=stride,
                exp=exp,
                se=se,
            )
            total += float(ms)
            if bmeta.noisy_rows > 0:
                block_noisy += 1
                has_noisy = True
            if bmeta.fallback_used:
                fallback_rows += 1
            if bmeta.has_std_missing:
                has_std_missing = True
            warn_rows += int(bmeta.warn_rows)
            reject_rows += int(bmeta.reject_rows)
            if math.isfinite(bmeta.max_noise_ratio):
                block_noises.append(float(bmeta.max_noise_ratio))

        mean_block_noise_ratio = 0.0
        if block_noises:
            mean_block_noise_ratio = float(np.mean(block_noises))

        return float(total), EncodingLatencyMeta(
            block_count=block_count,
            blocks_noisy=block_noisy,
            max_block_noise_ratio=float(max(block_noises)) if block_noises else 0.0,
            mean_block_noise_ratio=mean_block_noise_ratio,
            noisy_block_fraction=float(block_noisy / max(1, block_count)),
            fallback_rows=fallback_rows,
            has_noisy=has_noisy,
            has_std_missing=has_std_missing,
            warn_rows=warn_rows,
            reject_rows=reject_rows,
        )

    def predict_encoding_ms(self, enc: ArchEncoding) -> float:
        total, _ = self.predict_encoding_ms_with_meta(enc)
        return total
