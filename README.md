# v2_tensorrt_nas

## 项目定位

`v2_tensorrt_nas` 是一个面向 **NVIDIA GPU + TensorRT** 的硬件感知神经架构搜索（NAS）原型，目标数据集为 **SVHN / CIFAR-10 / CIFAR-100**。

核心思想是：

- 用 **Single Path One-Shot / Supernet** 训练共享权重；
- 用 **多目标进化搜索（NSGA-II）** 在离散架构空间中找 Pareto 前沿；
- 用 **TensorRT 延迟代理（LUT/预测器）+ 分层评估策略（L0/L1）** 约束搜索方向；
- 最终把最优候选导出并在 TensorRT 上实测延迟、输出报告。

整体目标不是一次性得到“一个点”，而是在可持续预算下不断改进前沿解（accuracy vs latency）。

## 关键技术栈与特性

- **训练器**：PyTorch（`cuda`）、可复现随机种子、支持 DSBN（dataset-specific BN）与多数据集共享 supernet。
- **搜索空间**：来自 `nas/spaces/cifar_space.py`，支持：
  - 阶段（stages）级别宽度离散选择；
  - Block 级别 op 选择（3x3/5x5 卷积、MBConv、可选 SE、skip）。
- **搜索算法**：
  - NSGA-II（`nas/search/nsga2.py`）做非支配排序与拥挤度选择；
  - 支持 crossover/mutation/去重/早期初始化；
  - 支持预算控制（`time_budget_hours`）与日志记录。
- **分层评估策略**：
  - **L0**：继承 supernet 权重 + BN 校准 + 小批次验证，速度快；
  - **L1**（可配）：对 top-k 架构做短时微调（`updates`）后复算（`eval_l0`），降低误筛风险；
  -（预留）**L2**：可在 finalize 流程中对候选做从头训练与 TensorRT 实测。
- **延迟建模**：
  - `latency/build_lut.py` 构建 layer/block LUT；
  - `latency/train_predictor.py` 基于 LUT 训练小模型；
  - `latency/oracle.py` 预测每个 candidate 延迟。
- **最终化**：
  - `nas/finalize/pipeline.py` 支持候选反解、逐数据集从头训练、导出 ONNX、构建 TensorRT engine、测量延迟并产出报告。

## 目录结构

- `nas/models/*`：supernet 与可导出的 fixed 网络定义
- `nas/spaces/*`：搜索空间与编码定义
- `nas/train/*`：supernet 训练、数据加载
- `nas/latency/*`：LUT 构建、特征、预测器、TensorRT 基准
- `nas/search/*`：L0/L1 评估与进化搜索主循环
- `nas/finalize/*`：候选最终化（train->onnx->engine->measure->report）
- `configs/*`：可运行示例配置
- `ast.md`：编解码/架构描述辅助文档

## 运行环境

至少安装：

```bash
pip install pyyaml
```

另外建议按项目实际环境补齐：

- PyTorch（带 CUDA）
- torchvision
- TensorRT Python API（如需 LUT/最终化测量）
- pycuda（如需测量）

> 当前默认配置支持 `use_fake: true`，可在 CPU/无完整推理依赖时快速 smoke 验证逻辑链路。

## 快速上手（推荐）

### 1) 训练 Supernet（smoke）

```bash
python -m nas.train_supernet --config configs/supernet_smoke.yaml
```

输出：

- `outputs/supernet_smoke/supernet.pt`（用于后续搜索的 checkpoint）

### 2) 构建延迟 LUT（smoke）

```bash
python -m nas.latency.build_lut --config configs/latency_smoke.yaml
```

输出：

- `outputs/latency_smoke/latency_lut.csv`
- `outputs/latency_smoke/lut_build.jsonl`

### 3) 训练延迟预测器（可选但推荐）

```bash
python -m nas.latency.train_predictor --config configs/latency_smoke.yaml
```

输出：

- `outputs/latency_smoke/latency_predictor.pt`

### 4) 运行进化搜索（带分层策略）

```bash
python -m nas.search.evo --config configs/search_smoke.yaml --time_budget_hours 0.005
```

说明：

- `search_smoke.yaml` 中已内置 `search.l1`，可控制 L1 参与策略。
- 结果写入：
  - `outputs/search_smoke/evo_log.jsonl`
  - `outputs/search_smoke/pareto_front.jsonl`
  - `outputs/search_smoke/best_candidate.json`
  - `outputs/search_smoke/search_result.json`

### 5) 最终化候选（逐数据集从头训练 + ONNX + TensorRT）

```bash
python -m nas.finalize --config configs/finalize_smoke.yaml
```

输出：

- `outputs/finalize_smoke/model_*.pt`
- `outputs/finalize_smoke/model_*.onnx`
- `outputs/finalize_smoke/model_*.engine`
- `outputs/finalize_smoke/report.md`
- `outputs/finalize_smoke/report.json`

## 配置字段速查

### 通用字段

- `run.out_dir`, `run.name`：输出目录
- `seed`：全局随机种子
- `device`：`cuda` / `cpu`
- `data`：`root/use_fake/batch_size/num_workers/val_fraction`
- `space`：supernet 搜索空间（`stem_out/stage_blocks/stage_base_channels/stage_downsample/width_multipliers`）

### `train`（supernet）

- `steps`：训练步数
- `lr`, `momentum`, `weight_decay`：优化器超参
- `dataset_weights`：每步采样数据集权重（svhn/cifar10/cifar100）

### `latency`

- `lut_csv`, `predictor_pt`：延迟资源路径
- `fp16/warmup_iters/measure_iters/workspace_mb/sample_count`：测量参数
- `predictor_lr/predictor_epochs`：训练预测器参数（可选）

### `search`

- `population_size/offspring_size/mutation_rate/crossover_rate/max_generations/log_every`
- `bn_calib_batches/val_batches`：L0 校准与验证批次数
- `time_budget_hours`：总预算（可命令行覆盖）
- `l1`（分层配置）：
  - `enabled`：是否开启 L1
  - `top_k`：每轮选 top-k 做 L1
  - `interval`：每隔多少代触发 L1
  - `updates`：L1 短训步数（越大越准确、越慢）
  - `bn_calib_batches/val_batches`：L1 再评估配置
  - `lr/momentum/weight_decay`：L1 微调优化参数

### `finalize`

- `arch_json`：候选架构路径（`best_candidate.json`）
- `epochs/lr/momentum/weight_decay/log_every`：逐数据集训练配置
- `fp16/workspace_mb/warmup_iters/measure_iters`：TensorRT 测量配置

## 日志与输出解读

- `evo_log.jsonl`：每代搜索摘要（best、pareto size、评估次数）
- `pareto_front.jsonl`：当前 Pareto 前沿明细
- `search_result.json`：最终返回的 best 架构与指标
- `best_candidate.json`：后续 `finalize` 的直接输入
- `report.md/json`：最终化后的完整结果（val/test/latency/路径）

## 目前状态（实现现状）

- 分层搜索（L0 + L1）已经接入并可运行；
- 关键链路从 `supernet -> latency oracle -> evolution -> finalize` 已打通；
- 仍建议后续补齐：更强 L1/L2 采样策略（比如与预算联动的动态 top-k、硬件约束先验、候选入围后额外再训）以进一步提升稳定性；
- 当前实现更偏工程可运行优先（MVP），后续可继续补上更完整的“24h 持续优化”监控和自动续跑机制。

## 许可证与用途

本项目用于研究/工程验证用途，后续可按你的内网/生产规范补充许可证与权限控制。
