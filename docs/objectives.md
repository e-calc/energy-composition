# Objectives and lifecycle tradeoffs

This page documents the task objective catalog in `ecalc.objectives`, how task loss $B(x)$ and
composed lifecycle energy combine into the tunable multi-objective function $B'(x; \lambda, N)$,
and worked results on an NVIDIA A40.

The core formulation, registry, Pareto frontier filter, and JSON serialization use only the Python
standard library. PyTorch loss modules and task metrics live in `ecalc.objectives.losses` and
`ecalc.objectives.metrics` (installed via `ecalc[capture]`).

## Selection methodology and optimization-space coverage

Objective functions are selected to span the core supervised and unsupervised ML optimization
families—classification, regression, object detection, and clustering—across three representative
domains: radio-frequency ML (RFML), computer vision (CV), and natural language processing (NLP).

Selection criteria:
1. **Task relevance and diversity**: cover single-label classification, continuous parameter
   regression, structured multi-term localization (object detection), and embedding/graph
   clustering rather than only cross-entropy.
2. **Differentiability and measurability**: every selected objective admits a self-contained
   PyTorch `nn.Module` implementation so it can both train models and be isolated as a measurable
   `ecalc` kernel (forward and backward).
3. **Energy-profile diversity**: span lightweight elementwise losses (cross-entropy, hinge, MSE,
   MAE) as well as compute- and memory-intensive structured losses (smooth top-k, differentiable
   k-means, graph normalized cut, YOLO26 composite loss, DETR bipartite matching).

### Coverage matrix

| Task | Domains | Objective Functions $B(x)$ | Evaluation Metrics | Representative Models / Datasets |
|---|---|---|---|---|
| Classification | RFML, CV, NLP | Cross-Entropy; Hinge (`MultiMarginLoss` / `HingeEmbeddingLoss`); Top-K | Accuracy, Top-K, Precision, Recall, F1 | `rf_vgg`, `rf_resnet`, `rf_lstm`, `vt_cnn2`, `resnet50`, `bert` / CSPB, CIFAR-10, CLINC, Banking77 |
| Regression | RFML | MSE; MAE | MSE, MAE | `rf_vgg`, `rf_resnet`, `rf_lstm`, `vt_cnn2` / RadChar |
| Object Detection | CV | YOLO26 Loss; DETR Bipartite Matching Loss; IoU Loss (`iou`/`giou`/`ciou`) | IoU, AP, mAP | `yolo26n/s/m/l/x`, `detr` / COCO, OnlyPlanes |
| Clustering | RFML, NLP | Differentiable k-Means (SSD); Normalized Cut | Rand Index, Purity, V-measure | `rf_vgg`, `rf_resnet`, `rf_lstm`, `oracle`, `bert` / ORACLE, TextClusterLab |

**Scope annotation.** The catalog covers 10 objective functions across 4 tasks and 7 `(task, domain)`
cells. Association-rule mining (e.g., confidence maximization) is intentionally excluded because it
is non-differentiable and outside neural accelerator kernel workloads; object detection is included
instead to cover composite multi-term losses common in deployed vision systems. NLP classification
is included in the catalog alongside NLP clustering because both share transformer backbones and
labeled intent benchmarks.

Inspect the catalog from the command line:

```bash
ecalc objectives list
ecalc objectives list --markdown
ecalc objectives list --domain rfml --json
```

## Lifecycle energy composition

For a candidate configuration $x$ executed on a platform, total lifecycle energy at deployment
scale $N$ (expected inference queries over the model's operational lifetime) is

```text
E_total(x; N) = E_train(x) + N · E_inf(x)
```

where:
- `E_step(x)` is composed via `ecalc.calculus` from a `TrainingStepSpec`:
  `Sequential((forward, [loss], backward, [optimizer]))`.
  Both `loss` and `optimizer` are optional nodes, so the same interface works with forward+backward
  databases and incorporates measured loss/optimizer kernels whenever present.
- `E_train(x) = train_steps · E_step(x)`.
- `E_inf(x) = E_fwd(batch_inf) / batch_inf` (joules per query).

```python
from ecalc.calculus import load
from ecalc.objectives import lifecycle_energy_from_database

database = load("data/signature_database.jsonl")
platform = database.platforms()[0]

energy = lifecycle_energy_from_database(
    database, "rf_vgg", platform,
    train_batch_size=32, inference_batch_size=32, train_steps=768, input_size=1024,
    objective="normalized_cut", optimizer="adamw",
)
print(energy.train_energy_joules, energy.total_energy(100_000))
```

## Tunable multi-objective function $B'(x; \lambda, N)$ and Pareto frontier

`TunableObjective` supports two scalarization modes alongside scale-free Pareto filtering:

1. **Raw mode** (`mode="raw"`, default, $\lambda \ge 0$):
   ```text
   B'(x; λ, N) = B(x) + λ · (E_train(x) + N · E_inf(x))
   ```
   Setting $\lambda = 0$ ranks by task loss alone; increasing $\lambda$ penalizes lifecycle joules.
2. **Normalized mode** (`mode="normalized"`, $\lambda \in [0, 1]$):
   ```text
   B'_norm(x; λ, N) = (1 − λ) · (B(x) / B_ref) + λ · (E_total(x; N) / E_ref)
   ```
   Normalizing by a reference configuration $(B_{\text{ref}}, E_{\text{ref}})$ makes $\lambda \in [0, 1]$
   dimensionless and comparable across losses with different scales and deployment scales $N$ spanning
   many orders of magnitude.
3. **Global Pareto frontier** `pareto_frontier(candidates, N, metric=...)`:
   Returns the non-dominated set $S_{\text{global}}(N)$ in $(E_{\text{total}}(x; N), \text{quality})$
   space, sorted by ascending energy. Re-evaluating for a new $(N, \lambda)$ requires only
   re-weighting and filtering—no retraining or re-profiling.

Studies are stored as JSON documents (`schema: "ecalc.objective_study/1"`) and queried via:

```bash
ecalc objectives frontier data/studies/cv_detection_yolo26_loss.json --scale 100000 --metric map
ecalc objectives rank     data/studies/cv_detection_yolo26_loss.json --lambda 0.2 --scale 100000 --mode normalized
```

## Worked results on the NVIDIA A40

All measurements below were taken on one NVIDIA A40 (300 W cap, FP32 with TF32, PyTorch 2.14,
Zeus with 3.0 s thermal warmup settle and `retain_graph=False` recurrent backward; loss and
optimizer kernels measured via `scripts/measure_lifecycle_kernels.py` and studies generated via
`scripts/run_objective_studies.py`).

### Measured loss and optimizer kernel energies

| Loss kernel (`fwd + bwd`) | Batch | Forward (mJ) | Backward (mJ) | Total step (mJ) |
|---|---:|---:|---:|---:|
| `hinge` (RFML, 8 classes) | 32 / 256 | 2.95 / 2.99 | 3.30 / 3.78 | 6.24 / 6.77 |
| `cross_entropy` (RFML, 8 classes) | 32 / 256 | 2.65 / 2.56 | 8.20 / 4.81 | 10.85 / 7.37 |
| `mse` (RFML, 2 targets) | 32 / 256 | 2.81 / 2.76 | 4.21 / 5.62 | 7.02 / 8.39 |
| `mae` (RFML, 2 targets) | 32 / 256 | 3.54 / 3.59 | 8.45 / 9.58 | 11.99 / 13.17 |
| `top_k` (RFML, $k=3$) | 32 / 256 | 27.97 / 27.62 | 41.67 / 42.94 | 69.64 / 70.56 |
| `differentiable_kmeans` (RFML, 8 clusters) | 32 / 256 | 20.25 / 21.43 | 79.57 / 84.31 | 99.82 / 105.74 |
| `normalized_cut` (RFML, 8 clusters) | 32 / 256 | 25.25 / 26.47 | 77.27 / 82.27 | 102.52 / 108.74 |
| `iou_loss` (CV, CIoU) | 1 / 8 | 71.61 / 72.24 | 188.14 / 189.95 | 259.76 / 262.18 |
| `detr_loss` (CV, 100 queries, 80 classes) | 1 / 8 | 140.79 / 609.17 | 171.24 / 229.28 | 312.03 / 838.45 |
| `yolo26_loss` (CV, 640×640, 80 classes) | 1 / 8 | 844.62 / 1,263.31 | 488.77 / 572.23 | 1,333.38 / 1,835.54 |

Measured `AdamW` optimizer steps range from 26.4–69.1 mJ across the RFML models (`rf_lstm`,
`rf_vgg`, `rf_resnet`) and from 366.2 mJ (`yolo26n`, 2.6 M params) to 2,148.4 mJ (`yolo26x`,
59.0 M params). Structured losses (`top_k`, `differentiable_kmeans`, `normalized_cut`,
`yolo26_loss`, `detr_loss`) are 10–250× more expensive than simple elementwise losses and account
for up to ~25% of a training step on small models.

### Whole training-step composition validation

Comparing composed `Sequential((forward, loss, backward, optimizer))` against end-to-end Zeus
measurements of full RFML training steps (`CrossEntropy` + `AdamW`):

| Model | Batch | Measured step (mJ) | `fwd + bwd` only | `fwd + loss + bwd + opt` |
|---|---:|---:|---:|---:|
| `rf_vgg` | 32 | 460.11 | 402.01 (−12.6%) | **447.13 (−2.8%)** |
| `rf_vgg` | 256 | 1,773.82 | 1,769.62 (−0.2%) | **1,811.26 (+2.1%)** |
| `rf_resnet` | 32 | 935.11 | 835.44 (−10.7%) | **915.38 (−2.1%)** |
| `rf_resnet` | 256 | 3,695.93 | 3,679.36 (−0.4%) | **3,755.84 (+1.6%)** |
| `rf_lstm` | 32 | 2,219.02 | 2,018.67 (−9.0%) | **2,055.91 (−7.4%)** |
| `rf_lstm` | 256 | 13,199.16 | 13,087.92 (−0.8%) | **13,121.69 (−0.6%)** |

At batch 256 all three RFML architectures compose within `−0.6%` to `+2.1%` of the measured
end-to-end training step (`rf_vgg`, `rf_resnet`, and `rf_lstm`), and at batch 32 `rf_vgg` and
`rf_resnet` compose within `−2.8%`.

### Representative tradeoff examples

- **Deployment-scale crossover (`rfml_classification_hinge`, $\lambda = 0.5$ normalized)**:
  - At $N = 1{,}000$ (training-dominated), `rf_vgg/bs=32` wins ($E_{\text{total}} = 343.1\text{ J}$)
    over `rf_resnet/bs=32` ($E_{\text{total}} = 706.2\text{ J}$, $B = 0.1912$).
  - At $N \ge 10^5$, the ranking flips to `rf_resnet/bs=32`, whose lower loss outweighs its higher
    energy at balanced $\lambda = 0.5$.
- **Scale-dependent frontier membership (`rfml_classification_top_k` & `rfml_clustering_normalized_cut`)**:
  - On `rfml_classification_top_k`, the Pareto frontier grows from `3/6` configurations at
    $N = 1{,}000$ to `4/6` at $N \ge 10^5$ as per-query inference efficiency separates batch sizes;
    on `rfml_clustering_normalized_cut`, it tightens from `4/6` at $N = 1{,}000$ to `3/6` at
    $N \ge 10^5$.
- **CV object detection (`cv_detection_yolo26_loss` & `cv_detection_iou_loss`, COCO val2017)**:
  - Across `yolo26{n, s, m, l, x}` at batch 1 and 8, real COCO `mAP` increases monotonically from
    `0.417` (`yolo26n`) to `0.600` (`yolo26x`) while gain-normalized `iou_loss` falls from `0.200`
    to `0.140`.
  - At $N = 10^5$, all five `bs=1` configurations are strictly dominated and pruned, leaving the
    five `bs=8` models on the `mAP` Pareto frontier (`39.6 kJ` to `381.3 kJ`). Under
    `cv_detection_iou_loss` ($\lambda = 0.5$), `yolo26s/bs=8` wins the balanced tradeoff while
    `yolo26x/bs=8` wins at $\lambda = 0$ and `yolo26n/bs=8` wins at $\lambda = 1$.

### Known scope limits

- Measurements reflect GPU energy only; host CPU data-loading and wall-power overhead are external
  to Zeus.
- Stored YOLO26 forward/backward pipelines use Conv+BN fused weights; RFML models have no batch
  normalization.
- The preliminary A40 loss/optimizer sweep ran with GPU persistence mode off and `repeats=1`; re-run
  with `sudo nvidia-smi -i 0 -pm 1` and `--repeats 3` for final reference databases.
