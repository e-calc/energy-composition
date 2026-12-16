"""Concrete ES-ML predicates for feasibility, composition validity, and dominance-based pruning.

Pure Python (standard library + ``ecalc.calculus`` + ``ecalc.objectives``).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping, Sequence

from ..calculus import static_power_watts
from ..objectives.lifecycle import Candidate, _quality_cost, pareto_frontier
from .core import Predicate, PredicateContext, PredicateResult, register_predicate


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _non_negative(name: str, value: float) -> float:
    value = _finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return value


def _positive(name: str, value: float) -> float:
    value = _finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return value


# ---- feasibility predicates ---------------------------------------------------------------------

@register_predicate("fits_memory")
@dataclasses.dataclass(frozen=True)
class FitsMemory(Predicate):
    """Holds when the configuration's memory footprint is within ``max_memory_bytes``."""

    max_memory_bytes: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_memory_bytes", _positive("max_memory_bytes", self.max_memory_bytes))

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        label = f"FitsMemory(max_bytes={self.max_memory_bytes:g})"
        mem = context.memory_bytes
        if mem is None and context.candidate is not None:
            raw = context.candidate.config.get("memory_bytes")
            if raw is not None:
                mem = float(raw)
        if mem is None:
            return PredicateResult(label, False, "memory_bytes not available in context or candidate.config")
        ok = mem <= self.max_memory_bytes
        rel = "<=" if ok else ">"
        return PredicateResult(label, ok, f"memory {mem:g} B {rel} {self.max_memory_bytes:g} B")

    def to_params(self) -> dict[str, Any]:
        return {"max_memory_bytes": self.max_memory_bytes}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "FitsMemory":
        return cls(float(params["max_memory_bytes"]))


@register_predicate("within_power_cap")
@dataclasses.dataclass(frozen=True)
class WithinPowerCap(Predicate):
    """Holds when average execution power (watts) does not exceed ``max_watts``."""

    max_watts: float
    stage: str = "inference"  # "inference" or "train_step" (used when evaluating a Candidate)

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_watts", _positive("max_watts", self.max_watts))
        if self.stage not in ("inference", "train_step"):
            raise ValueError(f"stage must be 'inference' or 'train_step', got {self.stage!r}")

    def _resolve_power(self, context: PredicateContext) -> float | None:
        if context.power_watts is not None:
            return float(context.power_watts)
        if context.estimate is not None and context.static_power is not None and context.estimate.time_seconds > 0:
            e = context.estimate.energy(context.static_power, negative_dynamic="allow")
            return e / context.estimate.time_seconds
        if context.candidate is not None:
            eng = context.candidate.energy
            if self.stage == "inference" and eng.inference_batch_time_seconds > 0:
                return eng.inference_batch_energy_joules / eng.inference_batch_time_seconds
            if self.stage == "train_step" and eng.train_step_time_seconds > 0:
                return eng.train_step_energy_joules / eng.train_step_time_seconds
        return None

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        label = f"WithinPowerCap(max_watts={self.max_watts:g}, stage={self.stage})"
        watts = self._resolve_power(context)
        if watts is None:
            return PredicateResult(label, False, "average power cannot be determined from context")
        ok = watts <= self.max_watts
        rel = "<=" if ok else ">"
        return PredicateResult(label, ok, f"power {watts:.2f} W {rel} {self.max_watts:.2f} W")

    def to_params(self) -> dict[str, Any]:
        return {"max_watts": self.max_watts, "stage": self.stage}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "WithinPowerCap":
        return cls(float(params["max_watts"]), str(params.get("stage", "inference")))


@register_predicate("meets_latency")
@dataclasses.dataclass(frozen=True)
class MeetsLatency(Predicate):
    """Holds when latency is within ``max_seconds``."""

    max_seconds: float
    stage: str = "inference_batch"  # "inference_batch", "inference_per_query", or "train_step"

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_seconds", _positive("max_seconds", self.max_seconds))
        if self.stage not in ("inference_batch", "inference_per_query", "train_step"):
            raise ValueError(f"unknown stage {self.stage!r}")

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        label = f"MeetsLatency(max_s={self.max_seconds:g}, stage={self.stage})"
        latency: float | None = None
        if context.estimate is not None:
            latency = context.estimate.time_seconds
        elif context.candidate is not None:
            eng = context.candidate.energy
            if self.stage == "inference_batch" and eng.inference_batch_time_seconds > 0:
                latency = eng.inference_batch_time_seconds
            elif self.stage == "inference_per_query" and eng.inference_batch_time_seconds > 0:
                latency = eng.inference_batch_time_seconds / eng.inference_batch_size
            elif self.stage == "train_step" and eng.train_step_time_seconds > 0:
                latency = eng.train_step_time_seconds
        if latency is None:
            return PredicateResult(label, False, "latency not available in context")
        ok = latency <= self.max_seconds
        rel = "<=" if ok else ">"
        return PredicateResult(label, ok, f"latency {latency * 1e3:.3f} ms {rel} {self.max_seconds * 1e3:.3f} ms")

    def to_params(self) -> dict[str, Any]:
        return {"max_seconds": self.max_seconds, "stage": self.stage}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "MeetsLatency":
        return cls(float(params["max_seconds"]), str(params.get("stage", "inference_batch")))


@register_predicate("meets_energy_budget")
@dataclasses.dataclass(frozen=True)
class MeetsEnergyBudget(Predicate):
    """Holds when lifecycle energy ``E_total(x; N) = E_train(x) + N * E_inf(x) <= max_joules``."""

    deployment_scale: float
    max_joules: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "deployment_scale", _non_negative("deployment_scale", self.deployment_scale))
        object.__setattr__(self, "max_joules", _non_negative("max_joules", self.max_joules))

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        label = f"MeetsEnergyBudget(N={self.deployment_scale:g}, max_J={self.max_joules:g})"
        if context.candidate is None:
            return PredicateResult(label, False, "candidate is required")
        total = context.candidate.total_energy(self.deployment_scale)
        ok = total <= self.max_joules
        rel = "<=" if ok else ">"
        return PredicateResult(label, ok, f"E_total(N={self.deployment_scale:g}) = {total:.3f} J {rel} {self.max_joules:.3f} J")

    def to_params(self) -> dict[str, Any]:
        return {"deployment_scale": self.deployment_scale, "max_joules": self.max_joules}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "MeetsEnergyBudget":
        return cls(float(params["deployment_scale"]), float(params["max_joules"]))


@register_predicate("meets_metric_target")
@dataclasses.dataclass(frozen=True)
class MeetsMetricTarget(Predicate):
    """Holds when ``candidate.metrics[metric]`` meets ``threshold``."""

    metric: str
    threshold: float
    higher_is_better: bool = True

    def __post_init__(self) -> None:
        if not self.metric:
            raise ValueError("metric must be non-empty")
        object.__setattr__(self, "threshold", _finite("threshold", self.threshold))

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        op = ">=" if self.higher_is_better else "<="
        label = f"MeetsMetricTarget({self.metric} {op} {self.threshold:g})"
        if context.candidate is None:
            return PredicateResult(label, False, "candidate is required")
        if self.metric not in context.candidate.metrics:
            return PredicateResult(label, False, f"metric {self.metric!r} missing from candidate")
        val = context.candidate.metrics[self.metric]
        ok = val >= self.threshold if self.higher_is_better else val <= self.threshold
        rel = op if ok else ("<" if self.higher_is_better else ">")
        return PredicateResult(label, ok, f"{self.metric}={val:.4f} {rel} {self.threshold:.4f}")

    def to_params(self) -> dict[str, Any]:
        return {"metric": self.metric, "threshold": self.threshold, "higher_is_better": self.higher_is_better}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "MeetsMetricTarget":
        return cls(str(params["metric"]), float(params["threshold"]), bool(params.get("higher_is_better", True)))


@register_predicate("meets_loss_target")
@dataclasses.dataclass(frozen=True)
class MeetsLossTarget(Predicate):
    """Holds when task objective loss ``B(x) <= max_loss``."""

    max_loss: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_loss", _finite("max_loss", self.max_loss))

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        label = f"MeetsLossTarget(B <= {self.max_loss:g})"
        if context.candidate is None:
            return PredicateResult(label, False, "candidate is required")
        val = context.candidate.loss_value
        ok = val <= self.max_loss
        rel = "<=" if ok else ">"
        return PredicateResult(label, ok, f"B(x)={val:.4f} {rel} {self.max_loss:.4f}")

    def to_params(self) -> dict[str, Any]:
        return {"max_loss": self.max_loss}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "MeetsLossTarget":
        return cls(float(params["max_loss"]))


# ---- composition & validity predicates ----------------------------------------------------------

@register_predicate("platform_compatible")
@dataclasses.dataclass(frozen=True)
class PlatformCompatible(Predicate):
    """Holds when two platforms match or every priced leaf in an estimate matches its platform."""

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        label = "PlatformCompatible()"
        if context.platform is not None and context.other_platform is not None:
            ok = context.platform == context.other_platform
            rel = "==" if ok else "!="
            return PredicateResult(label, ok, f"{context.platform} {rel} {context.other_platform}")
        if context.candidate is not None and context.other_candidate is not None:
            p1, p2 = context.candidate.energy.platform, context.other_candidate.energy.platform
            ok = p1 == p2
            return PredicateResult(label, ok, f"{p1} {'==' if ok else '!='} {p2}")
        if context.estimate is not None:
            bad = [
                leaf.specification.key
                for leaf in context.estimate.leaves
                if leaf.signature is not None and leaf.signature.platform != context.estimate.platform
            ]
            ok = not bad
            return PredicateResult(label, ok, "all signatures match platform" if ok else f"mismatched kernels: {bad}")
        return PredicateResult(label, False, "two platforms, two candidates, or an estimate are required")

    def to_params(self) -> dict[str, Any]:
        return {}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "PlatformCompatible":
        return cls()


@register_predicate("complete_estimate")
@dataclasses.dataclass(frozen=True)
class CompleteEstimate(Predicate):
    """Holds when every kernel in an ``Estimate`` has a signature (zero missing kernels)."""

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        label = "CompleteEstimate()"
        if context.estimate is None:
            return PredicateResult(label, False, "estimate is required")
        n_missing = len(context.estimate.missing)
        ok = n_missing == 0
        return PredicateResult(label, ok, "all kernels priced" if ok else f"{n_missing} missing kernel(s)")

    def to_params(self) -> dict[str, Any]:
        return {}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "CompleteEstimate":
        return cls()


@register_predicate("no_negative_dynamic")
@dataclasses.dataclass(frozen=True)
class NoNegativeDynamic(Predicate):
    """Holds when no overlapped kernel in ``estimate`` has negative dynamic energy under ``static_power``."""

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        label = "NoNegativeDynamic()"
        if context.estimate is None or context.static_power is None:
            return PredicateResult(label, False, "estimate and static_power are required")
        watts = static_power_watts(context.static_power, context.estimate.platform)
        offenders = [
            leaf.specification.key
            for leaf in context.estimate.leaves
            if leaf.overlapped and leaf.signature is not None and leaf.signature.dynamic_energy(watts) < 0
        ]
        ok = not offenders
        return PredicateResult(
            label,
            ok,
            "all overlapped kernels have d >= 0" if ok else f"negative dynamic energy on {len(offenders)} overlapped kernel(s)",
        )

    def to_params(self) -> dict[str, Any]:
        return {}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "NoNegativeDynamic":
        return cls()


@register_predicate("overlap_beneficial")
@dataclasses.dataclass(frozen=True)
class OverlapBeneficial(Predicate):
    """Holds when parallel overlap saves strictly more than ``min_saving_joules`` with valid ``d >= 0``."""

    min_saving_joules: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_saving_joules", _non_negative("min_saving_joules", self.min_saving_joules))

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        label = f"OverlapBeneficial(min_saving_J={self.min_saving_joules:g})"
        if context.estimate is None or context.static_power is None:
            return PredicateResult(label, False, "estimate and static_power are required")
        nd = NoNegativeDynamic().evaluate(context)
        if not nd.satisfied:
            return PredicateResult(label, False, f"overlap invalid: {nd.reason}", children=(nd,))
        watts = static_power_watts(context.static_power, context.estimate.platform)
        saving = context.estimate.cost.overlap_saving(watts)
        ok = saving > self.min_saving_joules
        rel = ">" if ok else "<="
        return PredicateResult(label, ok, f"overlap saving {saving * 1e3:.3f} mJ {rel} {self.min_saving_joules * 1e3:.3f} mJ")

    def to_params(self) -> dict[str, Any]:
        return {"min_saving_joules": self.min_saving_joules}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "OverlapBeneficial":
        return cls(float(params.get("min_saving_joules", 0.0)))


@register_predicate("within_composition_error")
@dataclasses.dataclass(frozen=True)
class WithinCompositionError(Predicate):
    """Holds when relative prediction error ``|E_pred - E_meas| / E_meas <= max_relative_error``."""

    max_relative_error: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_relative_error", _non_negative("max_relative_error", self.max_relative_error))

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        label = f"WithinCompositionError(eps <= {self.max_relative_error:.3f})"
        if context.estimate is None or context.static_power is None or context.measured_energy_joules is None:
            return PredicateResult(label, False, "estimate, static_power, and measured_energy_joules are required")
        meas = _positive("measured_energy_joules", context.measured_energy_joules)
        pred = context.estimate.energy(context.static_power, negative_dynamic="allow")
        eps = abs(pred - meas) / meas
        ok = eps <= self.max_relative_error
        rel = "<=" if ok else ">"
        return PredicateResult(label, ok, f"relative error {eps * 100:.2f}% {rel} {self.max_relative_error * 100:.2f}%")

    def to_params(self) -> dict[str, Any]:
        return {"max_relative_error": self.max_relative_error}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "WithinCompositionError":
        return cls(float(params["max_relative_error"]))


# ---- dominance & semantic pruning predicates ----------------------------------------------------

def _strictly_dominates(
    a: Candidate,
    b: Candidate,
    deployment_scale: float,
    metric: str | None,
    higher_is_better: bool | None,
) -> bool:
    ea, eb = a.total_energy(deployment_scale), b.total_energy(deployment_scale)
    qa = _quality_cost(a, metric, higher_is_better)
    qb = _quality_cost(b, metric, higher_is_better)
    return ea <= eb and qa <= qb and (ea < eb or qa < qb)


@register_predicate("dominates")
@dataclasses.dataclass(frozen=True)
class Dominates(Predicate):
    """Holds when ``context.candidate`` strictly dominates ``context.other_candidate`` at scale ``N``."""

    deployment_scale: float
    metric: str | None = None
    higher_is_better: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "deployment_scale", _non_negative("deployment_scale", self.deployment_scale))

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        q_lbl = self.metric or "loss"
        label = f"Dominates(N={self.deployment_scale:g}, quality={q_lbl})"
        if context.candidate is None or context.other_candidate is None:
            return PredicateResult(label, False, "candidate and other_candidate are required")
        a, b = context.candidate, context.other_candidate
        ok = _strictly_dominates(a, b, self.deployment_scale, self.metric, self.higher_is_better)
        ea, eb = a.total_energy(self.deployment_scale), b.total_energy(self.deployment_scale)
        qa = _quality_cost(a, self.metric, self.higher_is_better)
        qb = _quality_cost(b, self.metric, self.higher_is_better)
        verb = "dominates" if ok else "does not dominate"
        return PredicateResult(
            label, ok, f"{a.name} (E={ea:.2f}J, q={qa:.4f}) {verb} {b.name} (E={eb:.2f}J, q={qb:.4f})"
        )

    def to_params(self) -> dict[str, Any]:
        out: dict[str, Any] = {"deployment_scale": self.deployment_scale}
        if self.metric is not None:
            out["metric"] = self.metric
        if self.higher_is_better is not None:
            out["higher_is_better"] = self.higher_is_better
        return out

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "Dominates":
        return cls(
            float(params["deployment_scale"]),
            metric=params.get("metric"),
            higher_is_better=params.get("higher_is_better"),
        )


@register_predicate("pareto_optimal")
@dataclasses.dataclass(frozen=True)
class ParetoOptimal(Predicate):
    """Holds when ``context.candidate`` lies on the Pareto frontier ``S_global(N)`` of ``context.candidates``."""

    deployment_scale: float
    metric: str | None = None
    higher_is_better: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "deployment_scale", _non_negative("deployment_scale", self.deployment_scale))

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        q_lbl = self.metric or "loss"
        label = f"ParetoOptimal(N={self.deployment_scale:g}, quality={q_lbl})"
        if context.candidate is None:
            return PredicateResult(label, False, "candidate is required")
        pool = list(context.candidates) if context.candidates else [context.candidate]
        if context.candidate not in pool:
            pool.append(context.candidate)
        front = pareto_frontier(pool, self.deployment_scale, metric=self.metric, higher_is_better=self.higher_is_better)
        ok = context.candidate in front
        if ok:
            return PredicateResult(label, True, f"{context.candidate.name} is non-dominated at N={self.deployment_scale:g}")
        dominators = [
            c.name for c in pool
            if c != context.candidate and _strictly_dominates(c, context.candidate, self.deployment_scale, self.metric, self.higher_is_better)
        ]
        return PredicateResult(label, False, f"{context.candidate.name} dominated at N={self.deployment_scale:g} by {', '.join(dominators)}")

    def to_params(self) -> dict[str, Any]:
        out: dict[str, Any] = {"deployment_scale": self.deployment_scale}
        if self.metric is not None:
            out["metric"] = self.metric
        if self.higher_is_better is not None:
            out["higher_is_better"] = self.higher_is_better
        return out

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "ParetoOptimal":
        return cls(
            float(params["deployment_scale"]),
            metric=params.get("metric"),
            higher_is_better=params.get("higher_is_better"),
        )


@register_predicate("dominated_across_scale")
@dataclasses.dataclass(frozen=True)
class DominatedAcrossScale(Predicate):
    """Holds when some single candidate dominates ``context.candidate`` for EVERY ``N in [min_scale, max_scale]``.

    Because ``E_total(x; N) = E_train(x) + N * E_inf(x)`` is affine in ``N``, a single candidate
    ``y`` satisfies ``E_total(y; N) <= E_total(x; N)`` for all ``N in [N_min, N_max]`` if and only
    if the inequality holds at both endpoints ``N_min`` and ``N_max``. Combined with ``q(y) <= q(x)``
    (and strict inequality in quality or energy throughout the interval), ``x`` is provably
    prunable across the entire deployment-scale range.
    """

    min_scale: float
    max_scale: float
    metric: str | None = None
    higher_is_better: bool | None = None

    def __post_init__(self) -> None:
        lo = _non_negative("min_scale", self.min_scale)
        hi = _non_negative("max_scale", self.max_scale)
        if lo > hi:
            raise ValueError(f"min_scale ({lo}) must be <= max_scale ({hi})")
        object.__setattr__(self, "min_scale", lo)
        object.__setattr__(self, "max_scale", hi)

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        q_lbl = self.metric or "loss"
        label = f"DominatedAcrossScale(N=[{self.min_scale:g}, {self.max_scale:g}], quality={q_lbl})"
        if context.candidate is None:
            return PredicateResult(label, False, "candidate is required")
        cand = context.candidate
        witnesses = [
            other.name
            for other in context.candidates
            if other != cand
            and _strictly_dominates(other, cand, self.min_scale, self.metric, self.higher_is_better)
            and _strictly_dominates(other, cand, self.max_scale, self.metric, self.higher_is_better)
        ]
        ok = bool(witnesses)
        if ok:
            return PredicateResult(
                label,
                True,
                f"{cand.name} provably dominated across N in [{self.min_scale:g}, {self.max_scale:g}] by {', '.join(witnesses)}",
            )
        return PredicateResult(
            label, False, f"no single candidate dominates {cand.name} across all N in [{self.min_scale:g}, {self.max_scale:g}]"
        )

    def to_params(self) -> dict[str, Any]:
        out: dict[str, Any] = {"min_scale": self.min_scale, "max_scale": self.max_scale}
        if self.metric is not None:
            out["metric"] = self.metric
        if self.higher_is_better is not None:
            out["higher_is_better"] = self.higher_is_better
        return out

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "DominatedAcrossScale":
        return cls(
            float(params["min_scale"]),
            float(params["max_scale"]),
            metric=params.get("metric"),
            higher_is_better=params.get("higher_is_better"),
        )


# ---- semantic pruning helper --------------------------------------------------------------------

def filter_candidates(
    candidates: Sequence[Candidate],
    predicate: Predicate,
    *,
    base_context: PredicateContext | None = None,
) -> tuple[list[Candidate], list[tuple[Candidate, PredicateResult]]]:
    """Partition ``candidates`` into ``(kept, pruned_with_reasons)`` using ``predicate``."""
    pool = tuple(candidates)
    kept: list[Candidate] = []
    pruned: list[tuple[Candidate, PredicateResult]] = []
    for cand in pool:
        if base_context is None:
            ctx = PredicateContext(candidate=cand, candidates=pool, platform=cand.energy.platform)
        else:
            ctx = dataclasses.replace(
                base_context,
                candidate=cand,
                candidates=base_context.candidates or pool,
                platform=base_context.platform or cand.energy.platform,
            )
        res = predicate.evaluate(ctx)
        if res.satisfied:
            kept.append(cand)
        else:
            pruned.append((cand, res))
    return kept, pruned
