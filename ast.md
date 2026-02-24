# AST / 数据结构规范

本仓库实现的是“SPOS single-path supernet + 多目标进化搜索 +（可选）Bernoulli 可微采样门控 + TensorRT latency oracle”的工程化 NAS。为了便于编码、序列化、演化算子实现与日志记录，这里把核心 **Architecture Spec** 抽象成一套稳定的 AST（可视作 JSON-serializable 的数据结构）。

> 约定：本文档里的 AST 名称与字段会直接映射到代码里的 `dataclass` / `TypedDict`（见 `nas/spaces/encoding.py`）。

---

## 1. 基本类型

### 1.1 DatasetId

用于 DSBN/多 head 切换与评估指标聚合。

- `svhn`
- `cifar10`
- `cifar100`

### 1.2 Shape

- `N`：batch（推理测时固定 `N=1`）
- `C=3`：RGB
- `H=W=32`

---

## 2. 顶层 AST：`ArchSpec`

表示一个完整网络（不含训练权重）。

字段：

- `version: int`
  - 当前固定为 `1`（后续 AST 演进用）
- `stem: StemSpec`
- `stages: list[StageSpec]`
- `head: HeadSpec`

### 2.1 `StemSpec`

- `out_channels: int`
- `kernel: int`（默认 3）
- `stride: int`（默认 1）

### 2.2 `StageSpec`

一个 stage 是若干 blocks 的序列；stage 的第一个 block 可能负责下采样。

- `index: int`（从 0 开始）
- `out_channels: int`（该 stage 的目标输出通道，已做“宽度 choice”决策）
- `num_blocks: int`
- `downsample: bool`
  - 若为 `true`，则 stage 的第一个 block 的 `stride=2`，其余 blocks 的 `stride=1`
- `blocks: list[BlockSpec]`

约束：

- `len(blocks) == num_blocks`
- `blocks[0].stride == (2 if downsample else 1)`
- `blocks[i].stride == 1` for `i>0`

### 2.3 `BlockSpec`

一个 block 对应搜索空间里的一个离散选择（single-path 激活时每次只走一个 `BlockSpec`）。

- `op: OpType`
- `kernel: int | None`
  - `Conv` / `MBConv`：允许 `3` 或 `5`
  - `Skip`：必须为 `None`
- `expansion: int | None`
  - 仅 `MBConv` 有意义（允许 `2|4|6`）
- `se: bool | None`
  - 仅 `MBConv` 有意义
- `out_channels: int`
- `stride: int`（`1|2`）

#### 2.3.1 `OpType`

- `skip`
- `conv`
- `mbconv`

#### 2.3.2 语义约束

- `op=skip` 时：
  - `stride==1`
  - 输入输出通道必须一致（由上游 shape 推导）
- `op=conv` 时：
  - `kernel in {3,5}`
  - `expansion is None`
  - `se is None`
- `op=mbconv` 时：
  - `kernel in {3,5}`
  - `expansion in {2,4,6}`
  - `se in {true,false}`

### 2.4 `HeadSpec`

固定为全局平均池化 + dataset-specific 分类器头（多 head）。

- `type: str`（固定 `"gap_linear"`）
- `num_classes: dict[DatasetId, int]`
  - `svhn: 10`
  - `cifar10: 10`
  - `cifar100: 100`

---

## 3. 演化/编码 AST：`ArchToken`

进化搜索与日志记录使用更“扁平”的 token 形式，便于 mutation/crossover：

### 3.1 `StageWidthToken`

每个 stage 一个宽度 choice：

- `stage_index: int`
- `width_mult: float`
  - 允许集合：`{1.0, 1.25, 1.5, 2.0}`
- `out_channels: int`
  - `out_channels = round_to_multiple_of_8(base_channels[stage] * width_mult)`

### 3.2 `BlockToken`

每个 block 一个 token：

- `stage_index: int`
- `block_index: int`
- `op_id: int`
  - `0=skip, 1=conv3, 2=conv5, 3=mbconv3_e2, 4=mbconv3_e4, 5=mbconv3_e6, 6=mbconv5_e2, 7=mbconv5_e4, 8=mbconv5_e6`
- `se: int`
  - `0/1`（仅对 mbconv 生效；对其它 op 忽略并固定为 0）

> 说明：`BlockToken` 不直接包含 `stride/out_channels`，因为它们由 macro/stage_width 与位置规则推导（stage 首 block 可能 stride=2，stage `out_channels` 由 `StageWidthToken` 给出）。

### 3.3 `ArchEncoding`

用于磁盘存储/日志的结构：

- `version: int`（固定 1）
- `macro: MacroSpec`
- `stage_widths: list[StageWidthToken]`
- `blocks: list[BlockToken]`

其中 `MacroSpec`：

- `stem_out: int`
- `stage_blocks: list[int]`（例如 `[4,4,4]`）
- `stage_base_channels: list[int]`（例如 `[32,64,128]`）
- `stage_downsample: list[bool]`（例如 `[false,true,true]`）

---

## 4. AST → PyTorch Module 的映射

给定 `ArchSpec`：

1. `stem`：`ConvBNReLU(3 -> stem.out_channels)`
2. `stages[i]`：串联 `num_blocks` 个 `Block(op=...)`，并遵循 stride 规则
3. `head`：
   - `AdaptiveAvgPool2d(1)`
   - dataset-specific `Linear(C_last -> num_classes[dataset])`
4. BN：使用 DSBN（每个 dataset 一套 BN 参数与 running stats）

---

## 5. 版本演进

若未来需要扩展（例如引入 attention、更多 stage、INT8 量化标记、或 block-level LUT key），请通过：

1. 增加 `version`
2. 保持旧版本 decode 逻辑可用
3. 在 `nas/spaces/encoding.py` 中集中处理兼容性

