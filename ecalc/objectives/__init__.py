"""Tunable multi-objective lifecycle formulation and task objective catalog.

This package extends ``ecalc.calculus`` with:

- ``registry``: catalog of task objective functions, domains, tasks, and evaluation metrics.
- ``lifecycle``: lifecycle energy composition ``E_total(x; N) = E_train(x) + N * E_inf(x)``,
  tunable objective ``B'(x; lambda, N)``, Pareto frontier filtering, and JSON serialization.
- ``losses`` (optional, requires ``torch``): PyTorch ``nn.Module`` implementations of all cataloged
  objective functions so they can both train models and be captured as ``ecalc`` kernels.
- ``metrics`` (optional, requires ``torch`` / ``numpy``): evaluation metrics per task.

Importing ``ecalc.objectives`` uses only the Python standard library.
"""

from .lifecycle import (
    MODE_NORMALIZED,
    MODE_RAW,
    STUDY_SCHEMA,
    Candidate,
    LifecycleEnergy,
    ObjectiveStudy,
    ScoredCandidate,
    TrainingStepSpec,
    TunableObjective,
    compose_lifecycle_energy,
    dump_study,
    lifecycle_energy_from_database,
    load_study,
    loss_pipeline_name,
    optimizer_pipeline_name,
    pareto_frontier,
    rank_candidates,
    study_from_dict,
    study_to_dict,
    training_step_expression,
)
from .registry import (
    DOMAINS,
    OBJECTIVE_NAMES,
    OBJECTIVES,
    TASKS,
    ObjectiveSpec,
    coverage_markdown,
    coverage_matrix,
    get_objective,
    list_objectives,
)

__all__ = [
    "DOMAINS",
    "MODE_NORMALIZED",
    "MODE_RAW",
    "OBJECTIVES",
    "OBJECTIVE_NAMES",
    "STUDY_SCHEMA",
    "TASKS",
    "Candidate",
    "LifecycleEnergy",
    "ObjectiveSpec",
    "ObjectiveStudy",
    "ScoredCandidate",
    "TrainingStepSpec",
    "TunableObjective",
    "compose_lifecycle_energy",
    "coverage_markdown",
    "coverage_matrix",
    "dump_study",
    "get_objective",
    "lifecycle_energy_from_database",
    "list_objectives",
    "load_study",
    "loss_pipeline_name",
    "optimizer_pipeline_name",
    "pareto_frontier",
    "rank_candidates",
    "study_from_dict",
    "study_to_dict",
    "training_step_expression",
]
