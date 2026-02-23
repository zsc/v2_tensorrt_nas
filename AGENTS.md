下面我按你要求的顺序来：**先把算法路线选型讲清楚（结合你给的两篇：SPOS + Differentiable Bernoulli Sampling），再给一份 gemini-cli / codex 可直接照着实现的 SPEC markdown。**

---

## 1) 先校准你提到的两篇“可用点”各自适合放在哪

### arXiv:1904.00420（SPOS）适合做“主干搜索框架”

SPOS 的核心是 **single-path supernet**：训练时每次只激活一条路径/一个子网，减轻 one-shot NAS 里常见的 weight co-adaptation 问题；并且强调用 **evolutionary algorithm** 来很好地支持现实约束（例如低延迟）。([arXiv][1])

这跟你当前目标非常对齐：

* **24h search**：更像“持续跑、持续改善 Pareto/frontier”的工程型搜索，而不是一次性收敛到单点。
* **TensorRT 实测 latency**：Evo/采样型方法对“黑盒约束/不可微目标”更友好（即使你有 LUT/预测器，最后仍要用 TensorRT 实测做校准/重排）。

### arXiv:2303.09875（DMVFN）里的 Differentiable Bernoulli Sampling 更像“单步离散选择的可微门控技巧”

这篇本身是视频预测网络，但它明确用了 **differentiable routing module + differentiable Bernoulli sampling** 来生成 hard routing vector（离散路由向量）。
这恰好可以“借用”到 NAS / 动态网络里：当你想在训练时做 **hard choose**（只跑一条路径）但又希望对选择概率做梯度更新，它是一个很实用的门控机制（也可类比 ProxylessNAS 的思路）。

---

## 2) 你的约束下，NAS 算法要解决的“真正难点”

你这套需求里，算法的矛盾点主要是 4 个：

1. **Latency 目标最终必须以 TensorRT 实测为准**

   * 这意味着：搜索阶段即便用 LUT/预测器，也要设计“可校准、可重排、可迭代纠偏”的闭环。
   * GPU + TensorRT 下还有 kernel fusion、tactic 选择等因素，**纯 layer-lut 的可加性常常会被破坏**（但仍然是很好用的第一近似）。

2. **多数据集（SVHN/C10/C100）同时要好**

   * 这不是单任务 NAS。你要么做 multi-task supernet（共享 trunk + 数据集特定 head/BN），要么每个候选架构都训三份权重（很贵）。
   * 你提到“500s 同时训出三套模型”，更像是你准备做一种强工程优化的“快速 proxy 训练/评估”，那算法更适合 multi-fidelity / 两阶段筛选。

3. **24h search + 未来可持续加时间变更优**

   * 这更偏向 **持续产出 Pareto 前沿** 的方法（进化/NSGA-II/regularized evolution），而不是一次梯度收敛到一个架构就结束。

4. **你还要 layer-level LUT + 小模型外推（channel 变化）**

   * 这要求搜索算法能吃下一个“可快速查询的 latency oracle”（LUT/MLP），并允许你不断补点测量来提升 oracle 的可信度。

---

## 3) 候选算法路线对比（针对你的场景）

### 路线 A：SPOS / OFA 风格（One-shot + Sampling）+ 多目标进化搜索（推荐作为主线）

**核心：先把“可承权重的 supernet”训好，再用进化算法在离散空间里找 Pareto。**

* 为什么适合你

  * SPOS 本来就强调 single-path supernet，且用进化算法支持低延迟等约束。([arXiv][1])
  * OFA 类方法也常用 “latency lookup table + evolutionary search” 做快速搜索闭环。([OpenReview][2])
  * 进化搜索天然支持：

    * 多目标（accuracy vs latency）
    * 黑盒约束（TensorRT 实测重排）
    * 时间越多 Pareto 越好（继续跑就是了）

* 关键工程点（你这套必须补上的）

  1. **多数据集 supernet 训练**：推荐 trunk 共享 + dataset-specific BN（DSBN）+ dataset-specific classifier head
  2. **候选评估要分层**：

     * L0：supernet 继承权重快速评估（几十毫秒到几秒级）
     * L1：top-K 进行 500s 的快速训练/微调（更接近真实 acc 排名）
     * L2：最终入选架构做“更充分训练 + TensorRT 实测 latency”上榜

### 路线 B：ProxylessNAS / FBNet 风格（可微硬件约束）+ Bernoulli/二值门控（可作为加速/偏置机制）

ProxylessNAS 的要点是 **path-level binarization** 来把训练内存降到 single-path 级别，并且把硬件目标（latency）通过“latency regularization loss + latency prediction model”并入梯度优化。([Han Cai][3])

* 为什么你可能也会喜欢

  * 你已经在关注 differentiable Bernoulli sampling（DMVFN 的 routing）。
  * 如果你希望“训练时就往低延迟方向偏置”，那在 supernet 训练阶段引入 **可微门控 + latency penalty** 很有效。

* 但为什么我不建议把它当唯一主线

  * 纯梯度法容易“收敛到单点”，而你要的是 **可持续改进的产品级 Pareto**。
  * 多数据集 + latency +（可能还有宽度/深度）混在一起，bi-level/梯度稳定性会变得更脆，工程调参成本上升。
  * 最关键：最终 latency 以 TensorRT 实测为准（含 tactic/fusion），梯度里用的 latency surrogate 一定有偏差；进化/重排闭环更自然。

### 路线 C：黑盒（RL/EA）每个架构都训三套权重（不建议做主线）

你虽然说 500s 可以训三套，但 24h 也就 ~170 次完整评估量级（86400/500≈172），在大搜索空间里太少，除非搜索空间非常小或强先验很强。

---

## 4) 推荐的“主线方案”：SPOS 式 supernet + 多目标进化（NSGA-II/RegEvo）+ Bernoulli 门控作为可选增强

我建议你把系统设计成三层：

### (1) Supernet 训练（SPOS single-path）

* 每 step：

  * 采样一个子网（single-path）
  * 采样一个数据集（或按比例轮转 SVHN/C10/C100）
  * 前向/反向更新 shared weights
* 为了让三数据集不互相拖累：

  * DSBN：每个数据集一套 BN running stats / affine（γ/β）
  * Head：每个数据集一个 classifier head

> 这一步“训练稳定、便宜”，是你 24h 搜索可持续的地基。([arXiv][1])

### (2) Latency Oracle（layer LUT + 小模型外推）

* 你要求 layer-level LUT：就做，但要接受 “GPU/TensorRT 下不完全可加” 的现实，然后用两招缓解：

  1. **layer LUT + block LUT 并存**（至少对常见 fusion 单元：Conv+BN+ReLU、MBConv block、Residual block）
  2. **小模型预测 residual**：`lat_total ≈ sum(lat_layer) + g(global_features)`
* 训练小模型时，把 channel (Cin/Cout)、H/W、kernel、stride、groups、dtype、layout 等作为输入特征；用 log-latency 回归，外推更稳。

### (3) 搜索：多目标进化 + 分层评估 + TensorRT 实测闭环

* 个体编码：架构 token（每个 block 的 op、kernel、expansion、width、skip 等）
* 目标：

  * maximize：Acc_svhn / Acc_c10 / Acc_c100（或聚合为 mean + min）
  * minimize：Latency_trt_pred（或作为约束：lat<=budget）
* 搜索循环：

  1. 大量候选用 “继承权重 + LUT latency” 快速打分
  2. 选 top-K 做 500s 快速训练/微调再打分
  3. Pareto front 上的少数架构做 TensorRT 实测 latency + 更充分训练得到最终 test acc
  4. 把实测 latency 回灌到 oracle 数据集中，周期性更新预测器（闭环纠偏）

**Bernoulli 门控放在哪里最值：**

* 不要强行用它替代进化；而是用于 **supernet 训练阶段的“偏置采样”**：

  * 早期 uniform sampling（避免早熟）
  * 中后期引入可学习采样概率，并加 latency penalty（类似 ProxylessNAS 的精神）。([Han Cai][3])
  * DMVFN 那种 “differentiable Bernoulli sampling 产生 hard routing vector” 很适合做“只激活一条路径但仍可学概率”的实现方式。

---

# 5) gemini-cli / codex 可用的 SPEC（Markdown）

下面这份我按“工程可落地 + 能直接开干”的粒度写，默认你用 **PyTorch+CUDA** 训练、**TensorRT** 测速、搜索跑满 **24h**，并支持后续加时持续优化。

---

## SPEC: CUDA GPU Hardware-Aware NAS for SVHN/CIFAR10/CIFAR100 with TensorRT Latency

### 0. TL;DR

Build a hardware-aware NAS system on NVIDIA GPU:

* Search objective: high test accuracy on **SVHN / CIFAR-10 / CIFAR-100** + fast **TensorRT measured** inference latency.
* 24h search produces a Pareto set + a recommended “production candidate”.
* Training uses GPU; fast proxy training supports **~500s** to train/evaluate 3 dataset-specific models (or equivalent multi-task proxy).
* Latency oracle: **layer-level LUT + learned regressor** (supports channel extrapolation), optionally with block-level correction.

---

## 1. Goals

1. **Search** (24h budget):

   * Output top architectures balancing:

     * Accuracy on SVHN/C10/C100 (report validation + final test).
     * TensorRT latency (real measurement for finalists).
2. **Engineering**:

   * Fully automated pipeline: dataset → supernet training → latency LUT building → evolutionary search → finalize → export ONNX → build TensorRT engine → measure latency.
3. **Extensibility**:

   * Can continue search beyond 24h and improve Pareto frontier.
   * Latency oracle improves over time by adding real measurements.

---

## 2. Non-Goals

* Not targeting mobile NPUs / CPU inference.
* Not optimizing training throughput; optimize inference latency (TensorRT).
* Not implementing a new NAS theory paper; focus on robust production-grade system.

---

## 3. Key Decisions

### 3.1 NAS Paradigm (Chosen)

* **Primary**: SPOS-style single-path supernet training + **multi-objective evolutionary search** (NSGA-II or Regularized Evolution).
* **Optional enhancement**: differentiable Bernoulli gates to learn sampling probabilities during supernet training (hard single-path execution; gradients via STE / relaxed Bernoulli).

### 3.2 Multi-Dataset Handling

* Train a shared supernet trunk with:

  * **Dataset-specific BN (DSBN)**: separate BN stats/affines for SVHN/C10/C100.
  * **Dataset-specific classifier heads**.

### 3.3 Latency Objective

* Search uses predicted latency:

  * `lat_pred_total = sum(lat_pred_layer_i)` (baseline)
  * optional correction: `lat_pred_total += g(global_features)` (small MLP)
* Final selection uses **TensorRT measured** latency:

  * fixed input shape: `N=1, C=3, H=W=32`
  * dtype: FP16 by default (configurable)

---

## 4. Metrics

### 4.1 Accuracy

* Report:

  * Validation accuracy during search (fast estimate).
  * Final test accuracy after full training for finalists:

    * `acc_svhn_test`, `acc_c10_test`, `acc_c100_test`
* Aggregated score (for ranking convenience):

  * `acc_mean = mean(acc_svhn, acc_c10, acc_c100)`
  * `acc_min = min(acc_svhn, acc_c10, acc_c100)` (robustness)

### 4.2 Latency

* TensorRT end-to-end latency (ms), CUDA events timing:

  * Warmup: 200 iters
  * Measure: 1000 iters
  * Report p50 / p90 / mean (configurable)
* Also store predicted latency vs measured latency error.

### 4.3 Pareto

* Maintain Pareto set on:

  * maximize `acc_mean` (or 3D acc) and minimize `latency_ms`

---

## 5. System Architecture

### 5.1 Components

1. **Search Space**

   * Defines network macro-structure (stages/blocks).
   * Defines per-block discrete choices:

     * op type (e.g., conv3x3, conv5x5, mbconv k3/k5, skip, etc.)
     * width multipliers / channel options
     * expansion ratio (if mbconv-like)
     * optional: squeeze-excitation on/off
2. **Supernet Trainer**

   * Single-path sampling per step.
   * Multi-dataset loader and DSBN support.
3. **Latency Oracle Builder**

   * Layer benchmark generator → TensorRT engine build → timing.
   * LUT storage.
   * Regressor training for extrapolation.
4. **Evolutionary Search Engine**

   * Population init, mutation/crossover, selection.
   * Multi-objective ranking (NSGA-II) or constraint handling.
5. **Finalist Evaluator**

   * Retrain architecture from scratch (per dataset).
   * Export to ONNX.
   * Build TensorRT engine and measure.
6. **Experiment Manager**

   * Config, logging, checkpoints, artifact export.

---

## 6. Search Space Specification (Default)

### 6.1 Network Macro

* Input: 32×32 RGB.
* Stem: 3×3 conv → BN → ReLU.
* Stages: 3 stages with downsampling at stage boundaries.
* Blocks per stage: `[N1, N2, N3]` (configurable; default e.g. `[4, 4, 4]`).
* Head: global avg pool → dataset-specific linear classifier.

### 6.2 Block Choices

Each block chooses one candidate from a set:

* `Skip` (only if stride=1 and Cin=Cout)
* `Conv3x3`
* `Conv5x5`
* `MBConv(k=3, exp∈{2,4,6})`
* `MBConv(k=5, exp∈{2,4,6})`
* optional: `SE` toggle for MBConv

Width/channel choices:

* For each stage, choose `C_out ∈ {base, base*1.25, base*1.5, base*2.0}` (rounded to multiple of 8).

Constraint rules:

* If stride=2 (downsample block), `Skip` is disallowed.
* Ensure tensor shapes are consistent.

Encoding:

* Architecture = list of tokens, one per block:

  * `(op_id, k, exp, se, c_out_choice, skip_flag)`

---

## 7. Supernet Training

### 7.1 Data

* Datasets: SVHN, CIFAR-10, CIFAR-100.
* Standard augmentation (configurable):

  * CIFAR: random crop(32,pad=4), horizontal flip, cutout optional.
  * SVHN: mild augmentation (optional).

### 7.2 Sampling Strategy

* Phase A (warmup): uniform sampling over architectures for `T_warmup` steps.
* Phase B (main): still uniform OR enable learnable sampling probs:

  * For each block, learn logits over ops / width choices.
  * Sample hard one-hot via Bernoulli/categorical with straight-through estimator.
  * Add latency penalty to encourage efficient paths.

### 7.3 DSBN + Heads

* BN parameters:

  * `BN[dataset_id][layer_name]`
* Head parameters:

  * `FC[dataset_id]`

### 7.4 Loss

For a batch from dataset `d`:

* `L_task = CE(logits_d, labels)`
* optional latency regularization during Phase B:

  * `L = L_task + λ * log(lat_pred(arch) / lat_target)`
  * `λ` scheduled/annealed.

### 7.5 Outputs

* `supernet_weights.pt`
* `arch_sampling_logits.pt` (if enabled)
* training logs

---

## 8. Latency Oracle

### 8.1 LUT Schema (Layer-level)

For each layer instance type:

* layer_type: conv2d / depthwise_conv / pointwise_conv / linear / pooling / etc.
* params:

  * Cin, Cout, H, W
  * kernel_h, kernel_w
  * stride
  * padding
  * groups
  * dtype (fp16/fp32/int8)
  * activation fusion flag (conv+relu fused?)
* measured:

  * latency_ms_p50
  * latency_ms_mean
  * std
  * build_meta: TensorRT version, GPU name, tactic info (if available)

Store as `latency_lut.csv` (append-only).

### 8.2 Benchmark Procedure

* For each sampled config:

  1. Build minimal ONNX graph containing the layer (or common fused block).
  2. Build TensorRT engine (explicit batch).
  3. Warmup + timed runs with CUDA events.
  4. Save measurement.

Sampling strategy:

* Latin hypercube or stratified sampling across:

  * Cin/Cout ranges used by search space
  * kernel ∈ {1,3,5}
  * stride ∈ {1,2}
  * groups (1, Cin for depthwise)

### 8.3 Learned Extrapolator

Train a small regressor to predict log latency:

* Input features:

  * raw params + derived:

    * FLOPs
    * bytes_read/write (approx)
    * arithmetic_intensity = flops / bytes
    * log(Cin), log(Cout), log(HW)
* Model:

  * MLP (2–4 layers) or LightGBM (optional)
* Output:

  * `log_latency_ms`

Evaluation:

* Holdout split by “unseen channel sizes” to validate extrapolation.

Export:

* `latency_predictor.pt` + `latency_feature_spec.json`

---

## 9. Evolutionary Search

### 9.1 Objectives

* Primary multi-objective:

  * maximize `(acc_svhn_val, acc_c10_val, acc_c100_val)`
  * minimize `latency_pred_ms`
* Practical aggregated objectives for NSGA-II:

  * maximize `acc_mean_val`
  * maximize `acc_min_val`
  * minimize `latency_pred_ms`

### 9.2 Candidate Evaluation (Multi-fidelity)

Level-0 (cheap):

* Inherit weights from supernet.
* BN calibration: run `K_calib` batches per dataset to update BN running stats (no grad).
* Evaluate on a small validation subset per dataset (configurable).
* Compute `acc_mean_val_est`, `acc_min_val_est`.

Level-1 (mid, ~500s budget):

* For top-M candidates from L0:

  * quick finetune / short training (per dataset head + optionally last stage).
  * re-evaluate on larger val subset.

Level-2 (expensive finalists):

* Train from scratch to convergence policy (configurable) and measure TensorRT real latency.

### 9.3 Genetic Operators

* Mutation:

  * change op in 1–3 random blocks
  * change kernel size
  * change expansion
  * change stage width choice
* Crossover:

  * one-point crossover on block token list
* Constraints:

  * enforce shape consistency
  * optional: param/FLOPs max

### 9.4 Search Loop

* population size P (e.g., 256)
* generations G until time budget reached
* each generation:

  * evaluate new candidates (L0)
  * update Pareto front
  * periodically select top-M for L1
  * periodically sample a few for real TensorRT measurement and update oracle

Artifacts:

* `pareto_front.jsonl` (append)
* `topk_candidates.json`

---

## 10. Finalization & Reporting

### 10.1 Final Candidate Selection

Given Pareto front:

* choose:

  * “balanced”: best `acc_mean` under latency constraint `<= L_target`
  * “fastest”: minimal latency above accuracy floor
  * “best-acc”: maximal accuracy under a relaxed latency

### 10.2 Training from Scratch

For each finalist architecture:

* Train separate models for SVHN/C10/C100 (or reuse trunk init if desired).
* Save checkpoints + final test acc.

### 10.3 TensorRT Export & Measurement

* Export PyTorch → ONNX with fixed shape.
* Build TensorRT engine:

  * FP16 on by default
  * workspace size configurable
* Measure latency and save:

  * engine file
  * timing stats
  * GPU / driver / TRT version metadata

### 10.4 Output Report

Generate `report.md` + `report.json` including:

* Architecture spec (token list + human-readable)
* Params, FLOPs estimate
* Val acc estimates (L0/L1) and final test acc
* Predicted latency vs measured latency
* Pareto plot data (json; plotting optional)

---

## 11. CLI & Config

### 11.1 Commands

* `python -m nas.train_supernet --config configs/supernet.yaml`
* `python -m nas.latency.build_lut --config configs/latency.yaml`
* `python -m nas.latency.train_predictor --config configs/latency.yaml`
* `python -m nas.search.evo --config configs/search.yaml --time_budget_hours 24`
* `python -m nas.finalize --config configs/finalize.yaml --candidates topk_candidates.json`

### 11.2 Config Files (YAML)

* `supernet.yaml`: data, aug, optimizer, DSBN, sampling schedule
* `latency.yaml`: TRT settings, layer sampling ranges, predictor model
* `search.yaml`: population, objectives, L0/L1 budgets, latency constraint
* `finalize.yaml`: training schedule, TRT measurement settings

---

## 12. Repo Layout (Proposed)

```
nas/
  __init__.py
  spaces/
    cifar_space.py
    encoding.py
  models/
    supernet.py
    ops.py
    dsbn.py
  train/
    supernet_trainer.py
    dataloaders.py
    utils.py
  latency/
    trt_bench.py
    lut_store.py
    feature.py
    predictor.py
  search/
    evo.py
    nsga2.py
    evaluate.py
  export/
    onnx_export.py
    trt_build.py
    trt_measure.py
  finalize/
    train_from_scratch.py
    report.py
configs/
scripts/
tests/
```

---

## 13. Testing & Acceptance Criteria

1. **Correctness**

   * Search space can sample 10k architectures with valid shapes.
   * Supernet forward/backward works on GPU.
   * DSBN switches correctly per dataset.
2. **Latency Oracle**

   * LUT builder runs end-to-end and produces CSV.
   * Predictor achieves reasonable error on holdout (report MAPE / RMSE).
3. **Search**

   * 24h run produces:

     * non-empty Pareto front
     * top candidates exported
4. **Finalization**

   * At least 1 architecture:

     * trained on all 3 datasets
     * TensorRT latency measured successfully
     * report generated with all metrics

---

## 14. Milestones (Concrete Deliverables)

* M1: Search space + supernet + DSBN training (L0 evaluation)
* M2: TensorRT benchmarking harness + LUT schema + predictor training
* M3: Evolutionary search loop + Pareto tracking + checkpoint/resume
* M4: Finalize pipeline: retrain + export + TensorRT measure + report
* M5: Optional: Bernoulli gated sampling logits + latency-regularized supernet training

---

如果你愿意把“期望网络形态”再压得更具体（例如你更偏 ResNet-like 还是 MobileNet-like/MBConv-like，是否允许 attention、是否要 INT8），这份 SPEC 里 **Search Space** 和 **Latency LUT 需要覆盖的 layer/block 类型** 我也可以直接替你收敛成一个更“不会走歪、TensorRT 上更可能快”的最小可行集合；但即便不补充，上面这版已经能直接开工并且满足你“24h 出结果、还能持续迭代变更优”的产品路线。

[1]: https://arxiv.org/pdf/1904.00420?utm_source=chatgpt.com "arXiv:1904.00420v4 [cs.CV] 8 Jul 2020"
[2]: https://openreview.net/references/pdf?id=pR33lKOyg&utm_source=chatgpt.com "TRAIN ONE NETWORK AND SPECIALIZE IT FOR ..."
[3]: https://han-cai.github.io/selected_projects/proxyless_iclr.pdf?utm_source=chatgpt.com "PROXYLESSNAS: DIRECT NEURAL ARCHITECTURE ..."

