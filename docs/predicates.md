# Energy-semantics predicates (ES-ML)

`ecalc.predicates` encodes machine-readable first-order predicates over kernel signatures, composed
estimates, and lifecycle configurations. Predicates make feasibility constraints, composition
validity conditions, and dominance-based configuration pruning explicit, composable, and
serializable to JSON (`schema: "ecalc.predicate/1"`).

The package uses only the Python standard library.

## Structure and logical combinators

Every predicate evaluates a `PredicateContext` and returns a `PredicateResult(predicate, satisfied,
reason, children)` containing both the boolean outcome and an auditable trace of the numbers that
decided it.

Predicates compose with standard first-order connectives:

| Combinator | Python syntax | Serialized `"predicate"` | Meaning |
|---|---|---|---|
| Conjunction | `p1 & p2` or `And((p1, p2))` | `"and"` | all operands hold |
| Disjunction | `p1 \| p2` or `Or((p1, p2))` | `"or"` | at least one operand holds |
| Negation | `~p` or `Not(p)` | `"not"` | operand does not hold |
| Implication | `Implies(p, q)` | `"implies"` | `not p or q` |

## Predicate families

### 1. Feasibility predicates

Check hardware and mission constraints on a configuration or estimate:

| Predicate | Serialized name | Condition |
|---|---|---|
| `FitsMemory(max_memory_bytes)` | `"fits_memory"` | memory footprint $\le B_{\max}$ |
| `WithinPowerCap(max_watts, stage)` | `"within_power_cap"` | average power $E / T \le P_{\max}$ |
| `MeetsLatency(max_seconds, stage)` | `"meets_latency"` | execution duration $T \le T_{\max}$ |
| `MeetsEnergyBudget(deployment_scale, max_joules)` | `"meets_energy_budget"` | $E_{\text{train}}(x) + N \cdot E_{\text{inf}}(x) \le E_{\max}$ |
| `MeetsMetricTarget(metric, threshold, higher_is_better)` | `"meets_metric_target"` | task metric meets threshold |
| `MeetsLossTarget(max_loss)` | `"meets_loss_target"` | task objective $B(x) \le B_{\max}$ |

### 2. Composition and validity predicates

Encode the exactness and validity invariants of the energy calculus ([formalism.md](formalism.md)):

| Predicate | Serialized name | Condition |
|---|---|---|
| `PlatformCompatible()` | `"platform_compatible"` | platforms match across signatures or candidates |
| `CompleteEstimate()` | `"complete_estimate"` | zero missing kernels in an `Estimate` |
| `NoNegativeDynamic()` | `"no_negative_dynamic"` | every overlapped kernel has $d_k = E_k - s \cdot T_k \ge 0$ |
| `OverlapBeneficial(min_saving_joules)` | `"overlap_beneficial"` | `NoNegativeDynamic()` and $s \cdot (\sum T_i - T) > \Delta E_{\min}$ |
| `WithinCompositionError(max_relative_error)` | `"within_composition_error"` | $|E_{\text{pred}} - E_{\text{meas}}| / E_{\text{meas}} \le \tau$ |

### 3. Dominance and semantic pruning predicates

Eliminate provably suboptimal configurations before or during optimization:

| Predicate | Serialized name | Condition |
|---|---|---|
| `Dominates(deployment_scale, metric)` | `"dominates"` | $E_{\text{total}}(a; N) \le E_{\text{total}}(b; N)$ and $q(a) \le q(b)$ with at least one strict |
| `ParetoOptimal(deployment_scale, metric)` | `"pareto_optimal"` | $x \in S_{\text{global}}(N)$ |
| `DominatedAcrossScale(min_scale, max_scale, metric)` | `"dominated_across_scale"` | $\exists y \in S$ that dominates $x$ for every $N \in [N_{\min}, N_{\max}]$ |

#### Affine scale-interval dominance

Because lifecycle energy $E_{\text{total}}(x; N) = E_{\text{train}}(x) + N \cdot E_{\text{inf}}(x)$
is affine in $N$, the energy difference $E_{\text{total}}(y; N) - E_{\text{total}}(x; N)$ is linear
in $N$. Therefore, if a single configuration $y$ dominates $x$ at both endpoints $N_{\min}$ and
$N_{\max}$:

```text
Dominates(y, x, N_min)  AND  Dominates(y, x, N_max)
    ==>  ∀ N ∈ [N_min, N_max],  Dominates(y, x, N)
```

Checking the two endpoints is sufficient to prove that $x$ can be safely pruned across the entire
deployment-scale interval $[N_{\min}, N_{\max}]$ without evaluating intermediate scales.

## Library and CLI usage

```python
from ecalc.objectives import load_study
from ecalc.predicates import (
    DominatedAcrossScale,
    MeetsEnergyBudget,
    MeetsMetricTarget,
    dump_predicate,
    filter_candidates,
)

study = load_study("data/studies/cv_detection_yolo26_loss.json")
policy = (
    MeetsEnergyBudget(deployment_scale=100_000, max_joules=250_000)
    & MeetsMetricTarget("map", threshold=0.50, higher_is_better=True)
    & ~DominatedAcrossScale(min_scale=1_000, max_scale=10_000_000, metric="map")
)
dump_predicate(policy, "policy.json")

kept, pruned = filter_candidates(study.candidates, policy)
for cand, proof in pruned:
    print(cand.name, "->", proof.reason)
```

From the command line:

```bash
ecalc predicates check data/studies/cv_detection_yolo26_loss.json \
  --scale 100000 --max-joules 250000 \
  --metric map --min-metric 0.50 \
  --prune-scale-range 1000 10000000
```

On the A40 COCO study (`cv_detection_yolo26_loss.json`), this predicate prunes 7 of 10
configurations with machine-readable proofs—all five `bs=1` configurations are provably dominated
across $N \in [10^3, 10^7]$, `yolo26n/bs=8` fails `map >= 0.50`, and `yolo26x/bs=8` exceeds the
250 kJ budget—leaving `yolo26s/bs=8`, `yolo26m/bs=8`, and `yolo26l/bs=8`.

## File format (`ecalc.predicate/1`)

```json
{
  "schema": "ecalc.predicate/1",
  "predicate": "and",
  "operands": [
    {"predicate": "meets_energy_budget", "deployment_scale": 100000.0, "max_joules": 250000.0},
    {"predicate": "meets_metric_target", "metric": "map", "threshold": 0.5, "higher_is_better": true},
    {"predicate": "not", "operand": {"predicate": "dominated_across_scale", "min_scale": 1000.0, "max_scale": 10000000.0, "metric": "map"}}
  ]
}
```

`dump_predicate(pred, path)` and `load_predicate(path)` round-trip any predicate expression and
reject unknown schema versions with `SchemaVersionError`.
