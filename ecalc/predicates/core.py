"""Core predicate abstraction, logical combinators, and JSON serialization (``ecalc.predicate/1``).

Pure Python (standard library only).
"""

from __future__ import annotations

import abc
import dataclasses
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from ..calculus import Estimate, Platform, StaticPower
from ..calculus.errors import SchemaVersionError
from ..objectives.lifecycle import Candidate

PREDICATE_SCHEMA = "ecalc.predicate/1"

_REGISTRY: dict[str, Callable[[Mapping[str, Any]], "Predicate"]] = {}


def register_predicate(kind: str):
    """Decorator registering a predicate class under its serialized ``predicate`` type name."""
    def decorator(cls: type[Predicate]) -> type[Predicate]:
        if kind in _REGISTRY:
            raise ValueError(f"predicate kind {kind!r} is already registered")
        cls.KIND = kind
        _REGISTRY[kind] = cls.from_params
        return cls
    return decorator


@dataclasses.dataclass(frozen=True)
class PredicateResult:
    """Boolean outcome of evaluating a predicate, with a structured explanation trace."""

    predicate: str
    satisfied: bool
    reason: str
    children: tuple["PredicateResult", ...] = ()

    def __bool__(self) -> bool:
        return self.satisfied

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "predicate": self.predicate,
            "satisfied": self.satisfied,
            "reason": self.reason,
        }
        if self.children:
            out["children"] = [child.to_dict() for child in self.children]
        return out


@dataclasses.dataclass(frozen=True)
class PredicateContext:
    """Typed evaluation context supplied to a predicate."""

    candidate: Candidate | None = None
    other_candidate: Candidate | None = None
    candidates: tuple[Candidate, ...] = ()
    estimate: Estimate | None = None
    static_power: StaticPower | float | None = None
    measured_energy_joules: float | None = None
    platform: Platform | None = None
    other_platform: Platform | None = None
    memory_bytes: float | None = None
    power_watts: float | None = None
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "metadata", dict(self.metadata))


class Predicate(abc.ABC):
    """Base class for composable, JSON-serializable ES-ML predicates."""

    KIND: str = ""

    @abc.abstractmethod
    def evaluate(self, context: PredicateContext) -> PredicateResult:
        """Evaluate this predicate against ``context``."""

    @abc.abstractmethod
    def to_params(self) -> dict[str, Any]:
        """Serialize parameters (without ``predicate`` kind or top-level ``schema``)."""

    @classmethod
    @abc.abstractmethod
    def from_params(cls, params: Mapping[str, Any]) -> "Predicate":
        """Reconstruct a predicate from its parameter dictionary."""

    def to_node_dict(self) -> dict[str, Any]:
        return {"predicate": self.KIND, **self.to_params()}

    def __call__(self, context: PredicateContext) -> PredicateResult:
        return self.evaluate(context)

    def __and__(self, other: "Predicate") -> "And":
        left = self.operands if isinstance(self, And) else (self,)
        right = other.operands if isinstance(other, And) else (other,)
        return And(left + right)

    def __or__(self, other: "Predicate") -> "Or":
        left = self.operands if isinstance(self, Or) else (self,)
        right = other.operands if isinstance(other, Or) else (other,)
        return Or(left + right)

    def __invert__(self) -> "Not":
        return Not(self)


# ---- logical combinators ------------------------------------------------------------------------

@register_predicate("and")
@dataclasses.dataclass(frozen=True)
class And(Predicate):
    """Logical conjunction: all operand predicates must hold."""

    operands: tuple[Predicate, ...]

    def __post_init__(self) -> None:
        ops = tuple(self.operands)
        if not ops:
            raise ValueError("And requires at least one operand")
        object.__setattr__(self, "operands", ops)

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        results = tuple(op.evaluate(context) for op in self.operands)
        ok = all(r.satisfied for r in results)
        failed = [r.predicate for r in results if not r.satisfied]
        reason = "all conjuncts satisfied" if ok else f"failed: {', '.join(failed)}"
        return PredicateResult(
            predicate=f"({' AND '.join(r.predicate for r in results)})",
            satisfied=ok,
            reason=reason,
            children=results,
        )

    def to_params(self) -> dict[str, Any]:
        return {"operands": [op.to_node_dict() for op in self.operands]}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "And":
        return cls(tuple(_node_from_dict(p) for p in params["operands"]))


@register_predicate("or")
@dataclasses.dataclass(frozen=True)
class Or(Predicate):
    """Logical disjunction: at least one operand predicate must hold."""

    operands: tuple[Predicate, ...]

    def __post_init__(self) -> None:
        ops = tuple(self.operands)
        if not ops:
            raise ValueError("Or requires at least one operand")
        object.__setattr__(self, "operands", ops)

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        results = tuple(op.evaluate(context) for op in self.operands)
        ok = any(r.satisfied for r in results)
        passed = [r.predicate for r in results if r.satisfied]
        reason = f"satisfied by: {', '.join(passed)}" if ok else "no disjunct satisfied"
        return PredicateResult(
            predicate=f"({' OR '.join(r.predicate for r in results)})",
            satisfied=ok,
            reason=reason,
            children=results,
        )

    def to_params(self) -> dict[str, Any]:
        return {"operands": [op.to_node_dict() for op in self.operands]}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "Or":
        return cls(tuple(_node_from_dict(p) for p in params["operands"]))


@register_predicate("not")
@dataclasses.dataclass(frozen=True)
class Not(Predicate):
    """Logical negation."""

    operand: Predicate

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        child = self.operand.evaluate(context)
        ok = not child.satisfied
        reason = f"negated ({child.reason})"
        return PredicateResult(predicate=f"NOT({child.predicate})", satisfied=ok, reason=reason, children=(child,))

    def to_params(self) -> dict[str, Any]:
        return {"operand": self.operand.to_node_dict()}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "Not":
        return cls(_node_from_dict(params["operand"]))


@register_predicate("implies")
@dataclasses.dataclass(frozen=True)
class Implies(Predicate):
    """Logical implication: ``antecedent => consequent``."""

    antecedent: Predicate
    consequent: Predicate

    def evaluate(self, context: PredicateContext) -> PredicateResult:
        ant = self.antecedent.evaluate(context)
        con = self.consequent.evaluate(context)
        ok = (not ant.satisfied) or con.satisfied
        if not ant.satisfied:
            reason = "antecedent false (vacuously true)"
        elif con.satisfied:
            reason = "antecedent and consequent both true"
        else:
            reason = f"antecedent true but consequent failed ({con.reason})"
        return PredicateResult(
            predicate=f"({ant.predicate} => {con.predicate})",
            satisfied=ok,
            reason=reason,
            children=(ant, con),
        )

    def to_params(self) -> dict[str, Any]:
        return {"antecedent": self.antecedent.to_node_dict(), "consequent": self.consequent.to_node_dict()}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "Implies":
        return cls(_node_from_dict(params["antecedent"]), _node_from_dict(params["consequent"]))


# ---- serialization ------------------------------------------------------------------------------

def _node_from_dict(data: Mapping[str, Any]) -> Predicate:
    kind = data.get("predicate")
    if kind not in _REGISTRY:
        raise ValueError(f"unknown predicate kind {kind!r}; known: {sorted(_REGISTRY)}")
    params = {k: v for k, v in data.items() if k != "predicate"}
    return _REGISTRY[kind](params)


def predicate_to_dict(predicate: Predicate) -> dict[str, Any]:
    return {"schema": PREDICATE_SCHEMA, **predicate.to_node_dict()}


def predicate_from_dict(data: Mapping[str, Any]) -> Predicate:
    found = data.get("schema")
    if found != PREDICATE_SCHEMA:
        raise SchemaVersionError(f"expected schema {PREDICATE_SCHEMA!r}, found {found!r}")
    node = {k: v for k, v in data.items() if k != "schema"}
    return _node_from_dict(node)


def dump_predicate(predicate: Predicate, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(predicate_to_dict(predicate), indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def load_predicate(path: str | Path) -> Predicate:
    return predicate_from_dict(json.loads(Path(path).read_text()))
