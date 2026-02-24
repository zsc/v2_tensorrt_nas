from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

from nas.spaces.encoding import (
    ArchEncoding,
    ArchSpec,
    BlockSpec,
    BlockToken,
    HeadSpec,
    MacroSpec,
    StageSpec,
    StageWidthToken,
    StemSpec,
)


OP_IDS_ALL = (0, 1, 2, 3, 4, 5, 6, 7, 8)
OP_IDS_NO_SKIP = (1, 2, 3, 4, 5, 6, 7, 8)


@dataclass(frozen=True)
class CifarSearchSpace:
    macro: MacroSpec

    @property
    def num_stages(self) -> int:
        return len(self.macro.stage_blocks)

    def _max_stage_out(self, stage_index: int) -> int:
        return max(self.macro.stage_out_channels(stage_index, m) for m in self.macro.width_multipliers)

    def random_encoding(self, rng: random.Random) -> ArchEncoding:
        stage_widths: list[StageWidthToken] = []
        for i in range(self.num_stages):
            width_mult = rng.choice(list(self.macro.width_multipliers))
            out_ch = self.macro.stage_out_channels(i, width_mult)
            stage_widths.append(StageWidthToken(stage_index=i, width_mult=width_mult, out_channels=out_ch))

        blocks: list[BlockToken] = []
        stem_out = self.macro.stem_out
        prev_stage_out = stem_out
        for s in range(self.num_stages):
            stage_out = stage_widths[s].out_channels
            for b in range(self.macro.stage_blocks[s]):
                stride = 2 if (self.macro.stage_downsample[s] and b == 0) else 1
                cin = prev_stage_out if b == 0 else stage_out
                cout = stage_out
                skip_ok = stride == 1 and cin == cout
                op_id = rng.choice(OP_IDS_ALL if skip_ok else OP_IDS_NO_SKIP)
                se = 0
                if op_id >= 3:
                    se = int(rng.random() < 0.5)
                blocks.append(BlockToken(stage_index=s, block_index=b, op_id=op_id, se=se))
            prev_stage_out = stage_out

        enc = ArchEncoding(
            version=1,
            macro=self.macro,
            stage_widths=tuple(stage_widths),
            blocks=tuple(blocks),
        )
        return self.repair(enc, rng=rng)

    def repair(self, enc: ArchEncoding, rng: random.Random | None = None) -> ArchEncoding:
        if enc.version != 1:
            raise ValueError(f"Unsupported encoding version: {enc.version}")
        if enc.macro != self.macro:
            raise ValueError("Encoding macro does not match current search space macro.")
        if len(enc.stage_widths) != self.num_stages:
            raise ValueError("Invalid stage_widths length.")

        stage_widths: list[StageWidthToken] = []
        for i, tok in enumerate(enc.stage_widths):
            width_mult = float(tok.width_mult)
            if width_mult not in set(self.macro.width_multipliers):
                if rng is None:
                    width_mult = float(self.macro.width_multipliers[0])
                else:
                    width_mult = float(rng.choice(list(self.macro.width_multipliers)))
            out_ch = self.macro.stage_out_channels(i, width_mult)
            stage_widths.append(StageWidthToken(stage_index=i, width_mult=width_mult, out_channels=out_ch))

        blocks_by_pos: dict[tuple[int, int], BlockToken] = {(t.stage_index, t.block_index): t for t in enc.blocks}
        repaired_blocks: list[BlockToken] = []
        prev_stage_out = self.macro.stem_out
        for s in range(self.num_stages):
            stage_out = stage_widths[s].out_channels
            for b in range(self.macro.stage_blocks[s]):
                stride = 2 if (self.macro.stage_downsample[s] and b == 0) else 1
                cin = prev_stage_out if b == 0 else stage_out
                cout = stage_out
                t = blocks_by_pos.get((s, b), BlockToken(stage_index=s, block_index=b, op_id=1, se=0))
                skip_ok = stride == 1 and cin == cout
                op_id = int(t.op_id)
                if op_id == 0 and not skip_ok:
                    if rng is None:
                        op_id = 1
                    else:
                        op_id = int(rng.choice(OP_IDS_NO_SKIP))
                if op_id not in OP_IDS_ALL:
                    op_id = 1
                se = int(t.se)
                if op_id < 3:
                    se = 0
                else:
                    se = 1 if se else 0
                repaired_blocks.append(BlockToken(stage_index=s, block_index=b, op_id=op_id, se=se))
            prev_stage_out = stage_out

        return ArchEncoding(version=1, macro=self.macro, stage_widths=tuple(stage_widths), blocks=tuple(repaired_blocks))

    def decode(self, enc: ArchEncoding) -> ArchSpec:
        enc = self.repair(enc, rng=None)
        stem = StemSpec(out_channels=self.macro.stem_out, kernel=3, stride=1)

        blocks_by_pos: dict[tuple[int, int], BlockToken] = {(t.stage_index, t.block_index): t for t in enc.blocks}
        stages: list[StageSpec] = []
        prev_out = self.macro.stem_out
        for s in range(self.num_stages):
            stage_out = enc.stage_widths[s].out_channels
            blocks: list[BlockSpec] = []
            for b in range(self.macro.stage_blocks[s]):
                stride = 2 if (self.macro.stage_downsample[s] and b == 0) else 1
                cin = prev_out if b == 0 else stage_out
                cout = stage_out
                tok = blocks_by_pos[(s, b)]
                op_id = tok.op_id
                if op_id == 0:
                    if not (stride == 1 and cin == cout):
                        raise ValueError(f"Invalid skip at stage={s} block={b}: stride={stride} cin={cin} cout={cout}")
                    blocks.append(
                        BlockSpec(
                            op="skip",
                            kernel=None,
                            expansion=None,
                            se=None,
                            out_channels=cout,
                            stride=stride,
                        )
                    )
                elif op_id == 1:
                    blocks.append(BlockSpec(op="conv", kernel=3, expansion=None, se=None, out_channels=cout, stride=stride))
                elif op_id == 2:
                    blocks.append(BlockSpec(op="conv", kernel=5, expansion=None, se=None, out_channels=cout, stride=stride))
                elif op_id in {3, 4, 5, 6, 7, 8}:
                    k = 3 if op_id in {3, 4, 5} else 5
                    exp = {3: 2, 4: 4, 5: 6, 6: 2, 7: 4, 8: 6}[op_id]
                    blocks.append(
                        BlockSpec(
                            op="mbconv",
                            kernel=k,
                            expansion=exp,
                            se=bool(tok.se),
                            out_channels=cout,
                            stride=stride,
                        )
                    )
                else:
                    raise ValueError(f"Unknown op_id={op_id}")
            stages.append(
                StageSpec(
                    index=s,
                    out_channels=stage_out,
                    num_blocks=self.macro.stage_blocks[s],
                    downsample=bool(self.macro.stage_downsample[s]),
                    blocks=tuple(blocks),
                )
            )
            prev_out = stage_out

        head = HeadSpec(type="gap_linear", num_classes={"svhn": 10, "cifar10": 10, "cifar100": 100})
        return ArchSpec(version=1, stem=stem, stages=tuple(stages), head=head)

    def iter_block_positions(self) -> Iterable[tuple[int, int]]:
        for s in range(self.num_stages):
            for b in range(self.macro.stage_blocks[s]):
                yield (s, b)

