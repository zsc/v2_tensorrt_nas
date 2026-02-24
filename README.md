# v2_tensorrt_nas

## 项目定位

`v2_tensorrt_nas` 是一个面向 **NVIDIA GPU + TensorRT** 的硬件感知神经架构搜索（NAS）原型，目标数据集为 **SVHN / CIFAR-10 / CIFAR-100**。

核心思想是：

- 用 **Single Path One-Shot / Supernet** 训练共享权重；
- 用 **多目标进化搜索（NSGA-II）** 在离散架构空间中找 Pareto 前沿；
- 用 **TensorRT 延迟代理（LUT/预测器）+ 分层评估策略（L0/L1/L2）** 约束搜索方向；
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
  - **L2**（可配）：对 top-k 候选做 ONNX 导出 + TensorRT 构建/实测并回灌闭环，经常用于关键档位的硬件约束对齐。
- **延迟建模**：
  - `latency/build_lut.py` 构建 layer/block LUT；
  - 搜索与真实测量阶段持续回写 LUT，`search/evo.py` 的 L2 会把 `measure_engine_file` 的结果（含 `latency_ms_mean/p50/p90/std`）按可追溯 context 写入；
  - LUT 作为可复用资产：推荐统一 `latency.lut_csv` 落到共享路径，按 `context` 保留不同测量来源（如 `build_lut` / `search_l2` / 不同 FP16/Warmup/Measure 组合 / 不同机器）。
  - `latency/train_predictor.py` 基于 LUT 训练小模型；
  - `latency/oracle.py` 做多上下文匹配 + 去重样本筛选，并支持上下文权重配置（建议将 `run`/`runs` 降到 0.01 左右），优先命中同上下文样本；块级聚合时按 `latency_ms_std/sample_count` 加权，并对 `std/mean` 高噪声样本告警与降权（> `warn_noise_ratio` 告警，> `reject_noise_ratio` 剔除或回退），降低高噪声上下文对预测的影响；缺省场景使用 LUT 历史中位噪声率兜底。
  - 搜索阶段会产生日志事件 `latency_noise_alert`（包含告警/剔除行数、阈值和 `max_noise_ratio`），并在候选指标里附加：
    - `latency_block_warn_rows`
    - `latency_block_reject_rows`
    - `latency_block_noise_max`
    - `latency_block_noise_mean`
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

也建议导出算子 LUT 的 JSON，后续分析更方便：

```bash
python scripts/export_lut_json.py --input outputs/latency_smoke/latency_lut.csv --output outputs/latency_smoke/latency_lut.json --aggregate
```

输出：

- `outputs/latency_smoke/latency_lut.json`（逐行 LUT 记录 + 可按算子聚合）

### 4) 运行进化搜索（带分层策略）

```bash
python -m nas.search.evo --config configs/search_smoke.yaml --time_budget_hours 0.005
```

说明：

- `search_smoke.yaml` 中已内置 `search.l1`，可控制 L1 参与策略。可再开启 `search.l2` 与 `search.resume` 以启用 L2 闭环与续跑。
- 结果写入：
  - `outputs/search_smoke/evo_log.jsonl`
  - `outputs/search_smoke/pareto_front.jsonl`
- `outputs/search_smoke/best_candidate.json`
- `outputs/search_smoke/search_result.json`
- `outputs/search_smoke/search_state.json`
- `leaderboard.md`（可选：`python scripts/refresh_leaderboard.py --roots outputs --prefix search_smoke --output leaderboard.md`）

如果要跑 3 小时多 seed 的刷榜更推荐：

```bash
python scripts/run_leaderboard.py --base-config configs/search_3h.yaml --prefix search_lb3h --seeds 0,1,2,3,4,5,6,7,8,9 --time-budget-hours 3 --refresh-leaderboard --include-pareto --model-top-k 300 --model-output-json outputs/leaderboard_models_3h.json
```

可得到：

- `leaderboard.md`（按 run 的 run-level 汇总）
- `outputs/leaderboard_models_3h.json`（按模型签名去重后的模型级榜）
- `configs/search_3h.yaml` 已设置 `search.max_generations: 2000`，该参数会由时间预算主导，不再被 20 代上限卡住。

说明：

- 命令里的 `--time-budget-hours` 是**每个 seed 的预算**。如果你要总计约 3 小时，建议单个 seed（如 `--seeds 0`）或配合 `--time-budget-hours 3/seed_count`。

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
- `gating`（可选）：
  - `enabled`：是否启用可微门控采样（默认关闭）
  - `temp_start/temp_end/warmup_steps`：采样温度退火
  - `latency_reg_lambda`：延迟正则权重（> 0 启用）
  - `latency_target_ms`：延迟正则目标
  - `se_temp`：SE 分支采样温度
  - `lr_scale`：门控参数学习率倍率

### `latency`

- `lut_csv`, `predictor_pt`：延迟资源路径
- `fp16/warmup_iters/measure_iters/workspace_mb/sample_count`：测量参数
- `predictor_lr/predictor_epochs`：训练预测器参数（可选）
- `context_weights`：上下文字段加权（推荐将 `run`、`runs` 设为很小）
- `context_match_threshold`：最小上下文匹配得分（默认 0.7）
- `context_top_k`：每块选取上下文候选上限（默认 16）
- `warn_noise_ratio`：`std/mean` 告警阈值（默认 0.12）
- `reject_noise_ratio`：`std/mean` 剔除阈值（默认 0.30）
- `noise_alpha`：告警样本降权指数（默认 1.2）
- L0 阶段额外指标：
  - `latency_block_warn_rows`：高噪声（> `warn_noise_ratio`）样本数
  - `latency_block_reject_rows`：被剔除（> `reject_noise_ratio`）样本数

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
  - `train_scope`：`heads`（默认，训 heads）或 `all`（训全量参数）
- `l2`（可选）：
  - `enabled`：是否开启 L2
  - `top_k`：每次入围 top-k 的候选做 L2
  - `interval`：每隔多少代触发 L2
  - `fp16/workspace_mb/warmup_iters/measure_iters`：TensorRT 配置
  - `dataset_id`：L2 固定使用的数据集（默认 `cifar100`）
  - `trt_measurements_per_arch`：单候选重复实测次数（均值汇总）
- `selection`（可选）：
  - `top_k_candidates`：导出 Top-k 候选数量（默认 20）
  - `latency_budget_ms`：平衡候选精度约束（可选）
  - `fastest_acc_ratio`：若无预算时，`best_acc` 的比例阈值
  - `fastest_acc_min`：最快候选最低精度阈值
- L0 额外记录：
  - `latency_block_noisy_count/latency_block_noisy_fraction`
  - `latency_block_noise_max/latency_block_noise_mean`
  - `latency_lut_fallback_rows`
  - `latency_has_noisy_rows/latency_has_std_missing`
- `resume`：`true` 时恢复上次 `search_state.json`（含 RNG 与 L2 延迟反馈）
- `predictor_refresh`（可选）：
  - `enabled`：是否周期性重训 latency predictor
  - `interval_generations`：重训周期（代）
  - `min_l2_points`：触发重训所需新增 L2 点数
  - `min_lut_rows`：重训最小 LUT 行数
  - `predictor_lr/predictor_epochs/test_ratio`：重训参数

### `finalize`

- `arch_json`：候选架构路径（`best_candidate.json`）
- `epochs/lr/momentum/weight_decay/log_every`：逐数据集训练配置
- `fp16/workspace_mb/warmup_iters/measure_iters`：TensorRT 测量配置

## 日志与输出解读

- `evo_log.jsonl`：每代搜索摘要（best、pareto size、评估次数）
- `pareto_front.jsonl`：当前 Pareto 前沿明细
- `search_result.json`：最终返回的 best 架构与指标
- `best_candidate.json`：后续 `finalize` 的直接输入
- `topk_candidates.json`：Top-k 候选清单，含 `balanced/fastest/best_acc` 建议项
- `report.md/json`：最终化后的完整结果（val/test/latency/路径）

## 目前状态（实现现状）

- 分层搜索（L0 + L1）已经接入并可运行；
- 关键链路从 `supernet -> latency oracle -> evolution -> finalize` 已打通；
- L2（TensorRT 实测）已接入分层闭环，并支持 `search_state.json` 的续跑恢复；
- finalize 在 TensorRT 异常时可降级产出，避免流程中断；
- 当前实现更偏工程可运行优先（MVP），后续可继续补上更完整的动态预算调度与评估策略。

## 许可证与用途

本项目用于研究/工程验证用途，后续可按你的内网/生产规范补充许可证与权限控制。
