"""Machine-readable first-order predicates for Energy Semantics of ML (ES-ML).

This package provides composable, JSON-serializable predicates over energy signatures, composed
estimates, and lifecycle configurations:

- **Feasibility**: ``FitsMemory``, ``WithinPowerCap``, ``MeetsLatency``, ``MeetsEnergyBudget``,
  ``MeetsMetricTarget``, ``MeetsLossTarget``.
- **Composition validity**: ``PlatformCompatible``, ``CompleteEstimate``, ``NoNegativeDynamic``,
  ``OverlapBeneficial``, ``WithinCompositionError``.
- **Dominance & semantic pruning**: ``Dominates``, ``ParetoOptimal``, ``DominatedAcrossScale``,
  plus ``filter_candidates`` which returns kept configurations alongside proofs for pruned ones.
- **Logical combinators**: ``And`` (``&``), ``Or`` (``|``), ``Not`` (``~``), ``Implies``.

Uses only the Python standard library.
"""

from .core import (
    PREDICATE_SCHEMA,
    And,
    Implies,
    Not,
    Or,
    Predicate,
    PredicateContext,
    PredicateResult,
    dump_predicate,
    load_predicate,
    predicate_from_dict,
    predicate_to_dict,
    register_predicate,
)
from .rules import (
    CompleteEstimate,
    DominatedAcrossScale,
    Dominates,
    FitsMemory,
    MeetsEnergyBudget,
    MeetsLatency,
    MeetsLossTarget,
    MeetsMetricTarget,
    NoNegativeDynamic,
    OverlapBeneficial,
    ParetoOptimal,
    PlatformCompatible,
    WithinCompositionError,
    WithinPowerCap,
    filter_candidates,
)

__all__ = [
    "PREDICATE_SCHEMA",
    "And",
    "CompleteEstimate",
    "DominatedAcrossScale",
    "Dominates",
    "FitsMemory",
    "Implies",
    "MeetsEnergyBudget",
    "MeetsLatency",
    "MeetsLossTarget",
    "MeetsMetricTarget",
    "NoNegativeDynamic",
    "Not",
    "Or",
    "OverlapBeneficial",
    "ParetoOptimal",
    "PlatformCompatible",
    "Predicate",
    "PredicateContext",
    "PredicateResult",
    "WithinCompositionError",
    "WithinPowerCap",
    "dump_predicate",
    "filter_candidates",
    "load_predicate",
    "predicate_from_dict",
    "predicate_to_dict",
    "register_predicate",
]
