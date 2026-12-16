"""Lifecycle energy composition, tunable multi-objective scoring, and Pareto frontier filtering.

Given a candidate ML configuration ``x`` with task loss ``B(x)``, training energy ``E_train(x)``,
and per-query inference energy ``E_inf(x)``, the deployment-scale-dependent lifecycle energy is

    E_total(x; N) = E_train(x) + N * E_inf(x)

and the tunable multi-objective function is

    B'(x; lambda, N) = B(x) + lambda * E_total(x; N)                      (mode="raw")

or, when normalized against reference values ``(B_ref, E_ref)`` so ``lambda in [0, 1]`` is
dimensionless and comparable across tasks and scales,

    B'_norm(x; lambda, N) = (1 - lambda) * (B(x) / B_ref)
                          + lambda * (E_total(x; N) / E_ref)              (mode="normalized")

Pure Python (standard library + ``ecalc.calculus``).
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..calculus import (
    BACKWARD,
    DEFAULT_PRECISION,
    FORWARD,
    Expression,
    Platform,
    Sequential,
    SignatureDatabase,
    SignatureSource,
    StaticPower,
    evaluate,
    pipeline_name,
    static_power_watts,
)
from ..calculus.errors import SchemaVersionError
from ..calculus.serialization import platform_from_dict, platform_to_dict
from .registry import DOMAINS, OBJECTIVES, TASKS

MODE_RAW = "raw"
MODE_NORMALIZED = "normalized"
SCORING_MODES = (MODE_RAW, MODE_NORMALIZED)
STUDY_SCHEMA = "ecalc.objective_study/1"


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


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


# ---- lifecycle energy composition ---------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class TrainingStepSpec:
    """Expression components of one training step: forward, optional loss, backward, optional optimizer."""

    forward: Expression
    backward: Expression
    loss: Expression | None = None
    optimizer: Expression | None = None
    name: str = "training_step"

    def expression(self) -> Expression:
        return training_step_expression(
            self.forward, self.backward, loss=self.loss, optimizer=self.optimizer, name=self.name
        )


def training_step_expression(
    forward: Expression,
    backward: Expression,
    *,
    loss: Expression | None = None,
    optimizer: Expression | None = None,
    name: str = "training_step",
) -> Sequential:
    """Compose ``Sequential((forward, [loss], backward, [optimizer]))``."""
    parts: list[Expression] = [forward]
    if loss is not None:
        parts.append(loss)
    parts.append(backward)
    if optimizer is not None:
        parts.append(optimizer)
    return Sequential(tuple(parts), name=name)


@dataclasses.dataclass(frozen=True)
class LifecycleEnergy:
    """Composed training and inference energy of one configuration on a platform."""

    platform: Platform
    static_power_watts: float
    train_step_energy_joules: float
    train_steps: int
    train_batch_size: int
    inference_batch_energy_joules: float
    inference_batch_size: int
    train_step_time_seconds: float = 0.0
    inference_batch_time_seconds: float = 0.0
    train_step_energy_std_joules: float | None = None
    inference_batch_energy_std_joules: float | None = None
    train_provenance: Mapping[str, int] = dataclasses.field(default_factory=dict)
    inference_provenance: Mapping[str, int] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "static_power_watts", _non_negative("static_power_watts", self.static_power_watts))
        object.__setattr__(
            self, "train_step_energy_joules", _non_negative("train_step_energy_joules", self.train_step_energy_joules)
        )
        if isinstance(self.train_steps, bool) or not isinstance(self.train_steps, int) or self.train_steps < 0:
            raise ValueError(f"train_steps must be an integer >= 0, got {self.train_steps!r}")
        object.__setattr__(self, "train_batch_size", _positive_int("train_batch_size", self.train_batch_size))
        object.__setattr__(
            self,
            "inference_batch_energy_joules",
            _non_negative("inference_batch_energy_joules", self.inference_batch_energy_joules),
        )
        object.__setattr__(
            self, "inference_batch_size", _positive_int("inference_batch_size", self.inference_batch_size)
        )
        object.__setattr__(
            self, "train_step_time_seconds", _non_negative("train_step_time_seconds", self.train_step_time_seconds)
        )
        object.__setattr__(
            self,
            "inference_batch_time_seconds",
            _non_negative("inference_batch_time_seconds", self.inference_batch_time_seconds),
        )
        if self.train_step_energy_std_joules is not None:
            object.__setattr__(
                self,
                "train_step_energy_std_joules",
                _non_negative("train_step_energy_std_joules", self.train_step_energy_std_joules),
            )
        if self.inference_batch_energy_std_joules is not None:
            object.__setattr__(
                self,
                "inference_batch_energy_std_joules",
                _non_negative("inference_batch_energy_std_joules", self.inference_batch_energy_std_joules),
            )
        object.__setattr__(self, "train_provenance", dict(self.train_provenance))
        object.__setattr__(self, "inference_provenance", dict(self.inference_provenance))

    @property
    def train_energy_joules(self) -> float:
        """Total training energy ``E_train = train_steps * E_step``."""
        return self.train_steps * self.train_step_energy_joules

    @property
    def train_energy_std_joules(self) -> float | None:
        """Propagated standard deviation across ``train_steps`` independent steps."""
        if self.train_step_energy_std_joules is None:
            return None
        return math.sqrt(self.train_steps) * self.train_step_energy_std_joules

    @property
    def inference_energy_per_query_joules(self) -> float:
        """Inference energy per single input query ``E_inf = E_batch / B_inf``."""
        return self.inference_batch_energy_joules / self.inference_batch_size

    def total_energy(self, deployment_scale: float) -> float:
        """Lifecycle energy ``E_total(N) = E_train + N * E_inf`` in joules."""
        n = _non_negative("deployment_scale", deployment_scale)
        return self.train_energy_joules + n * self.inference_energy_per_query_joules

    def total_energy_std(self, deployment_scale: float) -> float | None:
        """Propagated standard deviation of ``E_total(N)`` when step & inference variances exist."""
        n = _non_negative("deployment_scale", deployment_scale)
        if self.train_step_energy_std_joules is None or self.inference_batch_energy_std_joules is None:
            return None
        train_var = self.train_steps * (self.train_step_energy_std_joules ** 2)
        inf_batches = n / self.inference_batch_size
        inf_var = inf_batches * (self.inference_batch_energy_std_joules ** 2)
        return math.sqrt(train_var + inf_var)

    def total_energy_confidence_interval(
        self, deployment_scale: float, *, z: float = 1.96
    ) -> tuple[float, float] | None:
        """Confidence interval ``(max(0, E - z*std), E + z*std)`` for ``E_total(N)``."""
        z = _non_negative("z", z)
        std = self.total_energy_std(deployment_scale)
        if std is None:
            return None
        mean = self.total_energy(deployment_scale)
        return (max(0.0, mean - z * std), mean + z * std)

    def train_fraction(self, deployment_scale: float) -> float:
        """Share of lifecycle energy spent in training at deployment scale ``N``."""
        total = self.total_energy(deployment_scale)
        return self.train_energy_joules / total if total > 0 else 0.0

    def to_dict(self) -> dict:
        out = {
            "platform": platform_to_dict(self.platform),
            "static_power_watts": self.static_power_watts,
            "train_step_energy_joules": self.train_step_energy_joules,
            "train_steps": self.train_steps,
            "train_batch_size": self.train_batch_size,
            "inference_batch_energy_joules": self.inference_batch_energy_joules,
            "inference_batch_size": self.inference_batch_size,
            "train_step_time_seconds": self.train_step_time_seconds,
            "inference_batch_time_seconds": self.inference_batch_time_seconds,
            "train_provenance": dict(self.train_provenance),
            "inference_provenance": dict(self.inference_provenance),
        }
        if self.train_step_energy_std_joules is not None:
            out["train_step_energy_std_joules"] = self.train_step_energy_std_joules
        if self.inference_batch_energy_std_joules is not None:
            out["inference_batch_energy_std_joules"] = self.inference_batch_energy_std_joules
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LifecycleEnergy":
        tr_std = data.get("train_step_energy_std_joules")
        inf_std = data.get("inference_batch_energy_std_joules")
        return cls(
            platform=platform_from_dict(data["platform"]),
            static_power_watts=float(data["static_power_watts"]),
            train_step_energy_joules=float(data["train_step_energy_joules"]),
            train_steps=int(data["train_steps"]),
            train_batch_size=int(data["train_batch_size"]),
            inference_batch_energy_joules=float(data["inference_batch_energy_joules"]),
            inference_batch_size=int(data["inference_batch_size"]),
            train_step_time_seconds=float(data.get("train_step_time_seconds", 0.0)),
            inference_batch_time_seconds=float(data.get("inference_batch_time_seconds", 0.0)),
            train_step_energy_std_joules=None if tr_std is None else float(tr_std),
            inference_batch_energy_std_joules=None if inf_std is None else float(inf_std),
            train_provenance=dict(data.get("train_provenance", {})),
            inference_provenance=dict(data.get("inference_provenance", {})),
        )


def compose_lifecycle_energy(
    source: SignatureSource,
    platform: Platform,
    static_power: StaticPower | float,
    train_step: TrainingStepSpec | Expression,
    inference_expression: Expression,
    *,
    train_steps: int,
    train_batch_size: int,
    inference_batch_size: int,
    on_missing: str = "raise",
    negative_dynamic: str = "raise",
) -> LifecycleEnergy:
    """Evaluate a training-step expression and an inference expression through ``ecalc.calculus``."""
    watts = static_power_watts(static_power, platform)
    step_expr = train_step.expression() if isinstance(train_step, TrainingStepSpec) else train_step
    train_est = evaluate(step_expr, source, platform, on_missing=on_missing)
    inf_est = evaluate(inference_expression, source, platform, on_missing=on_missing)
    return LifecycleEnergy(
        platform=platform,
        static_power_watts=watts,
        train_step_energy_joules=train_est.energy(watts, negative_dynamic=negative_dynamic),
        train_steps=train_steps,
        train_batch_size=train_batch_size,
        inference_batch_energy_joules=inf_est.energy(watts, negative_dynamic=negative_dynamic),
        inference_batch_size=inference_batch_size,
        train_step_time_seconds=train_est.time_seconds,
        inference_batch_time_seconds=inf_est.time_seconds,
        train_step_energy_std_joules=train_est.energy_std_joules,
        inference_batch_energy_std_joules=inf_est.energy_std_joules,
        train_provenance={k: v.kernel_count for k, v in train_est.by_provenance().items()},
        inference_provenance={k: v.kernel_count for k, v in inf_est.by_provenance().items()},
    )


def loss_pipeline_name(objective: str, batch_size: int, input_size: int, stage: str = "step") -> str:
    """Canonical pipeline name for a measured loss kernel (``forward``, ``backward``, or ``step``)."""
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}; known: {tuple(OBJECTIVES)}")
    if stage not in (FORWARD, BACKWARD, "step"):
        raise ValueError(f"stage must be 'forward', 'backward', or 'step', got {stage!r}")
    return f"loss/{objective}/batch_size={batch_size}/input_size={input_size}/{stage}"


def optimizer_pipeline_name(optimizer: str, model: str) -> str:
    """Canonical pipeline name for a measured optimizer step kernel."""
    return f"optimizer/{optimizer.strip().lower()}/{model}/step"


def lifecycle_energy_from_database(
    database: SignatureDatabase,
    model: str,
    platform: Platform,
    *,
    train_batch_size: int,
    inference_batch_size: int,
    train_steps: int,
    input_size: int,
    level: str = "module",
    precision: str = DEFAULT_PRECISION,
    objective: str | None = None,
    optimizer: str | None = None,
    loss_expression: Expression | None = None,
    optimizer_expression: Expression | None = None,
    use_formulas: bool = False,
    on_missing: str = "raise",
    negative_dynamic: str = "raise",
) -> LifecycleEnergy:
    """Compose lifecycle energy for a model whose forward/backward pipelines are in ``database``.

    When ``objective`` (or ``optimizer``) is given and no explicit ``loss_expression`` (or
    ``optimizer_expression``) is passed, looks up the corresponding stored pipeline via
    ``loss_pipeline_name`` / ``optimizer_pipeline_name`` if present in ``database``.
    """
    source: SignatureSource = database
    if use_formulas:
        from ..formula import with_formulas

        source = with_formulas(database)
    fwd_train_name = pipeline_name(model, train_batch_size, input_size, level, FORWARD, precision)
    bwd_train_name = pipeline_name(model, train_batch_size, input_size, level, BACKWARD, precision)
    fwd_inf_name = pipeline_name(model, inference_batch_size, input_size, level, FORWARD, precision)
    missing_pipelines = [
        name for name in (fwd_train_name, bwd_train_name, fwd_inf_name) if database.pipeline(name) is None
    ]
    if missing_pipelines:
        raise LookupError(f"missing pipeline(s) in database: {', '.join(missing_pipelines)}")
    fwd_train = database.pipeline(fwd_train_name)
    bwd_train = database.pipeline(bwd_train_name)
    fwd_inf = database.pipeline(fwd_inf_name)
    assert fwd_train is not None and bwd_train is not None and fwd_inf is not None

    if loss_expression is None and objective is not None:
        stored_loss = database.pipeline(loss_pipeline_name(objective, train_batch_size, input_size, "step"))
        if stored_loss is not None:
            loss_expression = stored_loss.expression
    if optimizer_expression is None and optimizer is not None:
        stored_opt = database.pipeline(optimizer_pipeline_name(optimizer, model))
        if stored_opt is not None:
            optimizer_expression = stored_opt.expression

    step = TrainingStepSpec(
        forward=fwd_train.expression,
        backward=bwd_train.expression,
        loss=loss_expression,
        optimizer=optimizer_expression,
        name=f"{model}/train_step/bs={train_batch_size}",
    )
    return compose_lifecycle_energy(
        source,
        platform,
        database.static_power(platform),
        step,
        fwd_inf.expression,
        train_steps=train_steps,
        train_batch_size=train_batch_size,
        inference_batch_size=inference_batch_size,
        on_missing=on_missing,
        negative_dynamic=negative_dynamic,
    )


# ---- tunable objective and Pareto frontier ------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Candidate:
    """One evaluated ML configuration with its task loss, metrics, and composed lifecycle energy."""

    name: str
    model: str
    objective: str
    loss_value: float
    energy: LifecycleEnergy
    metrics: Mapping[str, float] = dataclasses.field(default_factory=dict)
    config: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("candidate name must be non-empty")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"unknown objective {self.objective!r}; known: {tuple(OBJECTIVES)}")
        object.__setattr__(self, "loss_value", _finite("loss_value", self.loss_value))
        clean_metrics = {k: _finite(f"metrics[{k!r}]", v) for k, v in self.metrics.items()}
        object.__setattr__(self, "metrics", clean_metrics)
        object.__setattr__(self, "config", dict(self.config))

    def total_energy(self, deployment_scale: float) -> float:
        return self.energy.total_energy(deployment_scale)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "model": self.model,
            "objective": self.objective,
            "loss_value": self.loss_value,
            "energy": self.energy.to_dict(),
            "metrics": dict(self.metrics),
            "config": dict(self.config),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Candidate":
        return cls(
            name=str(data["name"]),
            model=str(data["model"]),
            objective=str(data["objective"]),
            loss_value=float(data["loss_value"]),
            energy=LifecycleEnergy.from_dict(data["energy"]),
            metrics=dict(data.get("metrics", {})),
            config=dict(data.get("config", {})),
        )


@dataclasses.dataclass(frozen=True)
class ScoredCandidate:
    """A candidate evaluated under a specific ``(lambda, N)`` setting."""

    candidate: Candidate
    score: float
    loss_value: float
    total_energy_joules: float
    train_energy_joules: float
    inference_energy_joules: float
    deployment_scale: float
    lam: float
    mode: str


@dataclasses.dataclass(frozen=True)
class TunableObjective:
    """Tunable lifecycle objective ``B'(x; lambda, N)``.

    ``mode="raw"``:
        ``B'(x; lambda, N) = B(x) + lambda * (E_train(x) + N * E_inf(x))``, ``lambda >= 0``.
    ``mode="normalized"``:
        ``B'_norm(x; lambda, N) = (1 - lambda) * (B(x) / B_ref) + lambda * (E_total(x; N) / E_ref)``,
        ``0 <= lambda <= 1``.
    """

    mode: str = MODE_RAW
    reference_loss: float | None = None
    reference_energy_joules: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in SCORING_MODES:
            raise ValueError(f"mode must be one of {SCORING_MODES}, got {self.mode!r}")
        if self.mode == MODE_NORMALIZED:
            if self.reference_loss is None or self.reference_energy_joules is None:
                raise ValueError("normalized mode requires both reference_loss and reference_energy_joules")
            object.__setattr__(self, "reference_loss", _positive("reference_loss", self.reference_loss))
            object.__setattr__(
                self, "reference_energy_joules", _positive("reference_energy_joules", self.reference_energy_joules)
            )
        else:
            if self.reference_loss is not None:
                object.__setattr__(self, "reference_loss", _positive("reference_loss", self.reference_loss))
            if self.reference_energy_joules is not None:
                object.__setattr__(
                    self, "reference_energy_joules", _positive("reference_energy_joules", self.reference_energy_joules)
                )

    @classmethod
    def from_reference(cls, reference: Candidate, deployment_scale: float) -> "TunableObjective":
        """Build a normalized tunable objective anchored at a baseline/reference candidate."""
        return cls(
            mode=MODE_NORMALIZED,
            reference_loss=_positive("reference.loss_value", reference.loss_value),
            reference_energy_joules=_positive("reference.total_energy", reference.total_energy(deployment_scale)),
        )

    def score(self, loss_value: float, total_energy_joules: float, lam: float) -> float:
        loss_value = _finite("loss_value", loss_value)
        total_energy_joules = _non_negative("total_energy_joules", total_energy_joules)
        lam = _non_negative("lam", lam)
        if self.mode == MODE_RAW:
            return loss_value + lam * total_energy_joules
        if lam > 1.0:
            raise ValueError(f"normalized mode requires 0 <= lam <= 1, got {lam!r}")
        assert self.reference_loss is not None and self.reference_energy_joules is not None
        return (1.0 - lam) * (loss_value / self.reference_loss) + lam * (
            total_energy_joules / self.reference_energy_joules
        )

    def evaluate_candidate(self, candidate: Candidate, lam: float, deployment_scale: float) -> ScoredCandidate:
        n = _non_negative("deployment_scale", deployment_scale)
        train_e = candidate.energy.train_energy_joules
        inf_e = n * candidate.energy.inference_energy_per_query_joules
        total_e = train_e + inf_e
        return ScoredCandidate(
            candidate=candidate,
            score=self.score(candidate.loss_value, total_e, lam),
            loss_value=candidate.loss_value,
            total_energy_joules=total_e,
            train_energy_joules=train_e,
            inference_energy_joules=inf_e,
            deployment_scale=n,
            lam=lam,
            mode=self.mode,
        )


def _quality_cost(candidate: Candidate, metric: str | None, higher_is_better: bool | None) -> float:
    """Quality expressed as a scalar to minimize (lower is better)."""
    if metric is None:
        return candidate.loss_value
    if metric not in candidate.metrics:
        raise KeyError(f"candidate {candidate.name!r} has no metric {metric!r}")
    value = candidate.metrics[metric]
    if higher_is_better is None:
        spec = OBJECTIVES[candidate.objective]
        if metric == spec.primary_metric:
            higher_is_better = spec.primary_metric_higher_is_better
        else:
            higher_is_better = metric not in ("mse", "mae", "loss")
    return -value if higher_is_better else value


def pareto_frontier(
    candidates: Sequence[Candidate],
    deployment_scale: float,
    *,
    metric: str | None = None,
    higher_is_better: bool | None = None,
) -> list[Candidate]:
    """Non-dominated frontier ``S_global(N)`` in ``(E_total(N), quality)`` space.

    By default minimizes ``(E_total(N), loss_value)``. When ``metric`` is given, optimizes
    ``(E_total(N), metric)`` (maximizing the metric when ``higher_is_better`` is True).
    Returned sorted by ascending ``E_total(N)``.
    """
    n = _non_negative("deployment_scale", deployment_scale)
    if not candidates:
        return []
    points = [(c.total_energy(n), _quality_cost(c, metric, higher_is_better), idx, c) for idx, c in enumerate(candidates)]
    frontier: list[tuple[float, float, int, Candidate]] = []
    for e_i, q_i, idx_i, cand_i in points:
        dominated = False
        for e_j, q_j, idx_j, _ in points:
            if idx_i == idx_j:
                continue
            if e_j <= e_i and q_j <= q_i and (e_j < e_i or q_j < q_i):
                dominated = True
                break
        if not dominated:
            frontier.append((e_i, q_i, idx_i, cand_i))
    frontier.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in frontier]


def rank_candidates(
    candidates: Sequence[Candidate],
    lam: float,
    deployment_scale: float,
    *,
    objective: TunableObjective | None = None,
    pareto_only: bool = False,
) -> list[ScoredCandidate]:
    """Rank candidates by ``B'(x; lambda, N)`` ascending (best first)."""
    scorer = objective if objective is not None else TunableObjective(mode=MODE_RAW)
    pool = pareto_frontier(candidates, deployment_scale) if pareto_only else list(candidates)
    scored = [scorer.evaluate_candidate(c, lam, deployment_scale) for c in pool]
    scored.sort(key=lambda item: (item.score, item.total_energy_joules, item.candidate.name))
    return scored


# ---- study serialization ------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ObjectiveStudy:
    """A collection of evaluated candidates for a task/domain/objective on a platform."""

    name: str
    domain: str
    task: str
    objective: str
    platform: Platform
    candidates: tuple[Candidate, ...]
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.domain not in DOMAINS:
            raise ValueError(f"unknown domain {self.domain!r}; known: {DOMAINS}")
        if self.task not in TASKS:
            raise ValueError(f"unknown task {self.task!r}; known: {TASKS}")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"unknown objective {self.objective!r}; known: {tuple(OBJECTIVES)}")
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def pareto(
        self,
        deployment_scale: float,
        *,
        metric: str | None = None,
        higher_is_better: bool | None = None,
    ) -> list[Candidate]:
        return pareto_frontier(self.candidates, deployment_scale, metric=metric, higher_is_better=higher_is_better)

    def rank(
        self,
        lam: float,
        deployment_scale: float,
        *,
        mode: str = MODE_RAW,
        reference_name: str | None = None,
        pareto_only: bool = False,
    ) -> list[ScoredCandidate]:
        if mode == MODE_RAW:
            scorer = TunableObjective(mode=MODE_RAW)
        elif mode == MODE_NORMALIZED:
            if not self.candidates:
                return []
            if reference_name is not None:
                matches = [c for c in self.candidates if c.name == reference_name]
                if not matches:
                    raise KeyError(f"no candidate named {reference_name!r}")
                ref = matches[0]
            else:
                ref = max(self.candidates, key=lambda c: c.total_energy(deployment_scale))
            scorer = TunableObjective.from_reference(ref, deployment_scale)
        else:
            raise ValueError(f"unknown mode {mode!r}; expected one of {SCORING_MODES}")
        return rank_candidates(self.candidates, lam, deployment_scale, objective=scorer, pareto_only=pareto_only)


def study_to_dict(study: ObjectiveStudy) -> dict:
    return {
        "schema": STUDY_SCHEMA,
        "name": study.name,
        "domain": study.domain,
        "task": study.task,
        "objective": study.objective,
        "platform": platform_to_dict(study.platform),
        "candidates": [c.to_dict() for c in study.candidates],
        "metadata": dict(study.metadata),
    }


def study_from_dict(data: Mapping[str, Any]) -> ObjectiveStudy:
    found = data.get("schema")
    if found != STUDY_SCHEMA:
        raise SchemaVersionError(f"expected schema {STUDY_SCHEMA!r}, found {found!r}")
    allowed = {"schema", "name", "domain", "task", "objective", "platform", "candidates", "metadata"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"objective study: unknown fields {sorted(unknown)}")
    return ObjectiveStudy(
        name=str(data["name"]),
        domain=str(data["domain"]),
        task=str(data["task"]),
        objective=str(data["objective"]),
        platform=platform_from_dict(data["platform"]),
        candidates=tuple(Candidate.from_dict(c) for c in data["candidates"]),
        metadata=dict(data.get("metadata", {})),
    )


def dump_study(study: ObjectiveStudy, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(study_to_dict(study), indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def load_study(path: str | Path) -> ObjectiveStudy:
    return study_from_dict(json.loads(Path(path).read_text()))
