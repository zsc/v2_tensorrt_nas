from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from nas.models.dsbn import DSBatchNorm2d
from nas.models.slim import SlimmableConv2d, SlimmableDepthwiseConv2d, SlimmableLinear
from nas.spaces.encoding import ArchEncoding, DatasetId, MacroSpec


class SlimConvBNReLU(nn.Module):
    def __init__(self, *, max_in: int, max_out: int, kernel: int, stride: int) -> None:
        super().__init__()
        self.conv = SlimmableConv2d(max_in, max_out, kernel_size=kernel, stride=stride, padding=kernel // 2, bias=False)
        self.bn = DSBatchNorm2d(max_out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, dataset_id: DatasetId, in_ch: int, out_ch: int) -> torch.Tensor:
        x = self.conv(x, in_channels=in_ch, out_channels=out_ch)
        x = self.bn(x, dataset_id=dataset_id, channels=out_ch)
        return self.act(x)


class SlimMBConv(nn.Module):
    def __init__(self, *, max_in: int, max_out: int, kernel: int, stride: int, expansion: int, se_ratio: float = 0.25) -> None:
        super().__init__()
        self.max_in = int(max_in)
        self.max_out = int(max_out)
        self.kernel = int(kernel)
        self.stride = int(stride)
        self.expansion = int(expansion)
        self.se_ratio = float(se_ratio)

        self.max_mid = self.max_in * self.expansion
        self.max_se_hidden = max(1, int(self.max_mid * self.se_ratio))

        self.expand = SlimmableConv2d(self.max_in, self.max_mid, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = DSBatchNorm2d(self.max_mid)
        self.dw = SlimmableDepthwiseConv2d(self.max_mid, kernel_size=self.kernel, stride=self.stride, padding=self.kernel // 2, bias=False)
        self.bn2 = DSBatchNorm2d(self.max_mid)

        self.se_reduce = SlimmableConv2d(self.max_mid, self.max_se_hidden, kernel_size=1, stride=1, padding=0, bias=True)
        self.se_expand = SlimmableConv2d(self.max_se_hidden, self.max_mid, kernel_size=1, stride=1, padding=0, bias=True)

        self.project = SlimmableConv2d(self.max_mid, self.max_out, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = DSBatchNorm2d(self.max_out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, dataset_id: DatasetId, in_ch: int, out_ch: int, use_se: bool) -> torch.Tensor:
        residual = x
        mid = int(in_ch * self.expansion)

        out = self.expand(x, in_channels=in_ch, out_channels=mid)
        out = self.bn1(out, dataset_id=dataset_id, channels=mid)
        out = self.act(out)

        out = self.dw(out, channels=mid)
        out = self.bn2(out, dataset_id=dataset_id, channels=mid)
        out = self.act(out)

        if use_se:
            s = F.adaptive_avg_pool2d(out, 1)
            hidden = max(1, int(mid * self.se_ratio))
            s = self.se_reduce(s, in_channels=mid, out_channels=hidden)
            s = self.act(s)
            s = self.se_expand(s, in_channels=hidden, out_channels=mid)
            s = torch.sigmoid(s)
            out = out * s

        out = self.project(out, in_channels=mid, out_channels=out_ch)
        out = self.bn3(out, dataset_id=dataset_id, channels=out_ch)

        if self.stride == 1 and in_ch == out_ch:
            out = out + residual
        return out


class MixedBlock(nn.Module):
    def __init__(self, *, max_in: int, max_out: int, stride: int) -> None:
        super().__init__()
        self.max_in = int(max_in)
        self.max_out = int(max_out)
        self.stride = int(stride)

        ops: dict[str, nn.Module] = {}
        ops["1"] = SlimConvBNReLU(max_in=self.max_in, max_out=self.max_out, kernel=3, stride=self.stride)
        ops["2"] = SlimConvBNReLU(max_in=self.max_in, max_out=self.max_out, kernel=5, stride=self.stride)
        ops["3"] = SlimMBConv(max_in=self.max_in, max_out=self.max_out, kernel=3, stride=self.stride, expansion=2)
        ops["4"] = SlimMBConv(max_in=self.max_in, max_out=self.max_out, kernel=3, stride=self.stride, expansion=4)
        ops["5"] = SlimMBConv(max_in=self.max_in, max_out=self.max_out, kernel=3, stride=self.stride, expansion=6)
        ops["6"] = SlimMBConv(max_in=self.max_in, max_out=self.max_out, kernel=5, stride=self.stride, expansion=2)
        ops["7"] = SlimMBConv(max_in=self.max_in, max_out=self.max_out, kernel=5, stride=self.stride, expansion=4)
        ops["8"] = SlimMBConv(max_in=self.max_in, max_out=self.max_out, kernel=5, stride=self.stride, expansion=6)
        self.ops = nn.ModuleDict(ops)

    def forward(
        self,
        x: torch.Tensor,
        dataset_id: DatasetId,
        in_ch: int,
        out_ch: int,
        op_id: int,
        se: int,
        op_weights: torch.Tensor | None = None,
        se_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if op_weights is None:
            return self._forward_discrete(x=x, dataset_id=dataset_id, in_ch=in_ch, out_ch=out_ch, op_id=op_id, se=se)

        if se_weights is None:
            se_weights = torch.tensor([1.0, 0.0], device=x.device, dtype=x.dtype)

        op_weights = torch.as_tensor(op_weights, dtype=x.dtype, device=x.device).reshape(-1)
        if op_weights.numel() < 9:
            pad = torch.zeros(9 - int(op_weights.numel()), dtype=x.dtype, device=x.device)
            op_weights = torch.cat([op_weights, pad], dim=0)
        elif op_weights.dim() != 1:
            op_weights = op_weights.reshape(-1)

        sel_op = int(torch.argmax(op_weights).item())
        if sel_op < 0 or sel_op > 8:
            sel_op = int(op_id)
        se_gate = torch.as_tensor(se_weights, dtype=x.dtype, device=x.device).reshape(-1)
        if se_gate.numel() < 2:
            se_gate = torch.cat([se_gate, torch.zeros(2 - int(se_gate.numel()), dtype=x.dtype, device=x.device),], dim=0)

        out = self._forward_discrete(
            x=x,
            dataset_id=dataset_id,
            in_ch=in_ch,
            out_ch=out_ch,
            op_id=sel_op,
            se=int(torch.argmax(se_gate).item()) if sel_op >= 3 else 0,
        )
        return out * op_weights[sel_op]

    def _forward_discrete(
        self,
        *,
        x: torch.Tensor,
        dataset_id: DatasetId,
        in_ch: int,
        out_ch: int,
        op_id: int,
        se: int,
    ) -> torch.Tensor:
        if op_id == 0:
            if self.stride != 1 or in_ch != out_ch:
                raise ValueError(f"Invalid skip: stride={self.stride} in_ch={in_ch} out_ch={out_ch}")
            return x
        if op_id in {1, 2}:
            return self.ops[str(op_id)](x, dataset_id=dataset_id, in_ch=in_ch, out_ch=out_ch)
        if op_id in {3, 4, 5, 6, 7, 8}:
            use_se = bool(int(se))
            return self.ops[str(op_id)](x, dataset_id=dataset_id, in_ch=in_ch, out_ch=out_ch, use_se=use_se)
        raise ValueError(f"Unknown op_id={op_id}")


@dataclass(frozen=True)
class SupernetBuildInfo:
    stage_max_out: tuple[int, ...]
    final_max_out: int


class Supernet(nn.Module):
    def __init__(self, macro: MacroSpec) -> None:
        super().__init__()
        self.macro = macro

        stage_max_out: list[int] = []
        for s in range(len(macro.stage_blocks)):
            stage_max_out.append(max(macro.stage_out_channels(s, m) for m in macro.width_multipliers))

        self.build_info = SupernetBuildInfo(stage_max_out=tuple(stage_max_out), final_max_out=stage_max_out[-1])

        self.stem_conv = nn.Conv2d(3, macro.stem_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = DSBatchNorm2d(macro.stem_out)
        self.stem_act = nn.ReLU(inplace=True)

        stages: list[nn.ModuleList] = []
        for s in range(len(macro.stage_blocks)):
            blocks: list[MixedBlock] = []
            for b in range(macro.stage_blocks[s]):
                stride = 2 if (macro.stage_downsample[s] and b == 0) else 1
                if s == 0 and b == 0:
                    max_in = macro.stem_out
                elif b == 0:
                    max_in = stage_max_out[s - 1]
                else:
                    max_in = stage_max_out[s]
                max_out = stage_max_out[s]
                blocks.append(MixedBlock(max_in=max_in, max_out=max_out, stride=stride))
            stages.append(nn.ModuleList(blocks))
        self.stages = nn.ModuleList(stages)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.heads = nn.ModuleDict(
            {
                "svhn": SlimmableLinear(max_in_features=self.build_info.final_max_out, out_features=10),
                "cifar10": SlimmableLinear(max_in_features=self.build_info.final_max_out, out_features=10),
                "cifar100": SlimmableLinear(max_in_features=self.build_info.final_max_out, out_features=100),
            }
        )

    def forward_logits(
        self,
        x: torch.Tensor,
        dataset_id: DatasetId,
        enc: ArchEncoding,
        *,
        op_weights: dict[tuple[int, int], torch.Tensor] | None = None,
        se_weights: dict[tuple[int, int], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if enc.macro != self.macro:
            raise ValueError("Encoding macro mismatch with supernet macro.")

        blocks_by_pos = {(t.stage_index, t.block_index): t for t in enc.blocks}
        stage_outs = [t.out_channels for t in enc.stage_widths]

        x = self.stem_conv(x)
        x = self.stem_bn(x, dataset_id=dataset_id, channels=self.macro.stem_out)
        x = self.stem_act(x)
        cur_ch = self.macro.stem_out

        for s, stage in enumerate(self.stages):
            out_ch = int(stage_outs[s])
            for b, blk in enumerate(stage):
                tok = blocks_by_pos[(s, b)]
                key = (int(tok.stage_index), int(tok.block_index))
                block_op_weights = None if op_weights is None else op_weights.get(key)
                block_se_weights = None if se_weights is None else se_weights.get(key)
                x = blk(
                    x,
                    dataset_id=dataset_id,
                    in_ch=cur_ch,
                    out_ch=out_ch,
                    op_id=tok.op_id,
                    se=tok.se,
                    op_weights=block_op_weights,
                    se_weights=block_se_weights,
                )
                cur_ch = out_ch
        x = self.pool(x).flatten(1)
        logits = self.heads[dataset_id](x, in_features=cur_ch)
        return logits

    @torch.no_grad()
    def calibrate_bn(self, loader: torch.utils.data.DataLoader, dataset_id: DatasetId, enc: ArchEncoding, num_batches: int) -> None:
        was_training = self.training
        self.train()

        for m in self.modules():
            if isinstance(m, DSBatchNorm2d):
                m.reset_running_stats_for_dataset(dataset_id)

        n = 0
        for images, _ in loader:
            images = images.to(next(self.parameters()).device, non_blocking=True)
            _ = self.forward_logits(images, dataset_id=dataset_id, enc=enc)
            n += 1
            if n >= num_batches:
                break

        if not was_training:
            self.eval()
