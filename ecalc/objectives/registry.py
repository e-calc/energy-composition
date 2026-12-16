"""Catalog of supported ML task objective functions, domains, tasks, and metrics.

Pure Python (standard library only). Covers classification, regression, object detection, and
clustering across radio-frequency ML (RFML), computer vision (CV), and natural language
processing (NLP).
"""

from __future__ import annotations

import dataclasses

DOMAINS: tuple[str, ...] = ("rfml", "cv", "nlp")
TASKS: tuple[str, ...] = ("classification", "regression", "object_detection", "clustering")


@dataclasses.dataclass(frozen=True)
class ObjectiveSpec:
    """Metadata describing a task objective function B(x) and its evaluation context."""

    name: str
    display_name: str
    task: str
    domains: tuple[str, ...]
    task_names: tuple[str, ...]
    metrics: tuple[str, ...]
    primary_metric: str
    primary_metric_higher_is_better: bool
    lower_is_better: bool = True
    description: str = ""
    reference_models: tuple[str, ...] = ()
    reference_datasets: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"{self.name}: unknown task {self.task!r}; expected one of {TASKS}")
        unknown_domains = [d for d in self.domains if d not in DOMAINS]
        if unknown_domains:
            raise ValueError(f"{self.name}: unknown domains {unknown_domains}; expected subset of {DOMAINS}")
        if self.primary_metric not in self.metrics:
            raise ValueError(f"{self.name}: primary_metric {self.primary_metric!r} must be in metrics {self.metrics}")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "task": self.task,
            "domains": list(self.domains),
            "task_names": list(self.task_names),
            "metrics": list(self.metrics),
            "primary_metric": self.primary_metric,
            "primary_metric_higher_is_better": self.primary_metric_higher_is_better,
            "lower_is_better": self.lower_is_better,
            "description": self.description,
            "reference_models": list(self.reference_models),
            "reference_datasets": list(self.reference_datasets),
        }


OBJECTIVES: dict[str, ObjectiveSpec] = {
    spec.name: spec
    for spec in (
        ObjectiveSpec(
            name="cross_entropy",
            display_name="Cross-Entropy",
            task="classification",
            domains=("rfml", "cv", "nlp"),
            task_names=("Modulation Recognition", "Image Classification", "Text Classification"),
            metrics=("accuracy", "top_k", "precision", "recall", "f1"),
            primary_metric="accuracy",
            primary_metric_higher_is_better=True,
            description="Standard negative log-likelihood loss over class logits.",
            reference_models=("rf_vgg", "rf_resnet", "rf_lstm", "vt_cnn2", "resnet50", "bert"),
            reference_datasets=("CSPB.ML.2018.R2", "CIFAR10", "CLINC", "Banking77"),
        ),
        ObjectiveSpec(
            name="hinge",
            display_name="Hinge",
            task="classification",
            domains=("rfml", "cv", "nlp"),
            task_names=("Modulation Recognition", "Image Classification", "Text Classification"),
            metrics=("accuracy", "top_k", "precision", "recall", "f1"),
            primary_metric="accuracy",
            primary_metric_higher_is_better=True,
            description="Margin-based classification loss (multi-class MultiMarginLoss or binary HingeEmbeddingLoss).",
            reference_models=("rf_vgg", "rf_resnet", "rf_lstm", "vt_cnn2", "resnet50", "bert"),
            reference_datasets=("CSPB.ML.2018.R2", "CIFAR10", "CLINC", "Banking77"),
        ),
        ObjectiveSpec(
            name="top_k",
            display_name="Top-K",
            task="classification",
            domains=("rfml", "cv", "nlp"),
            task_names=("Modulation Recognition", "Image Classification", "Text Classification"),
            metrics=("accuracy", "top_k", "precision", "recall", "f1"),
            primary_metric="top_k",
            primary_metric_higher_is_better=True,
            description="Smooth top-k classification surrogate loss optimizing top-k error directly.",
            reference_models=("rf_vgg", "rf_resnet", "rf_lstm", "vt_cnn2", "resnet50", "bert"),
            reference_datasets=("CSPB.ML.2018.R2", "CIFAR10", "CLINC", "Banking77"),
        ),
        ObjectiveSpec(
            name="mse",
            display_name="MSE",
            task="regression",
            domains=("rfml",),
            task_names=("Radar Characterization",),
            metrics=("mse", "mae"),
            primary_metric="mse",
            primary_metric_higher_is_better=False,
            description="Mean squared error loss for continuous signal parameter regression.",
            reference_models=("rf_vgg", "rf_resnet", "rf_lstm", "vt_cnn2"),
            reference_datasets=("RadChar",),
        ),
        ObjectiveSpec(
            name="mae",
            display_name="MAE",
            task="regression",
            domains=("rfml",),
            task_names=("Radar Characterization",),
            metrics=("mse", "mae"),
            primary_metric="mse",
            primary_metric_higher_is_better=False,
            description="Mean absolute error (L1) loss for outlier-robust continuous regression.",
            reference_models=("rf_vgg", "rf_resnet", "rf_lstm", "vt_cnn2"),
            reference_datasets=("RadChar",),
        ),
        ObjectiveSpec(
            name="yolo26_loss",
            display_name="YOLO26 Loss",
            task="object_detection",
            domains=("cv",),
            task_names=("Object Detection",),
            metrics=("iou", "ap", "map"),
            primary_metric="map",
            primary_metric_higher_is_better=True,
            description="Composite end-to-end object detection loss combining box regression and classification terms.",
            reference_models=("yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"),
            reference_datasets=("COCO", "OnlyPlanes"),
        ),
        ObjectiveSpec(
            name="detr_loss",
            display_name="DETR Bipartite Matching Loss",
            task="object_detection",
            domains=("cv",),
            task_names=("Object Detection",),
            metrics=("iou", "ap", "map"),
            primary_metric="map",
            primary_metric_higher_is_better=True,
            description="Hungarian bipartite matching loss combining classification cross-entropy, L1 box, and GIoU terms.",
            reference_models=("detr",),
            reference_datasets=("COCO", "OnlyPlanes"),
        ),
        ObjectiveSpec(
            name="iou_loss",
            display_name="IoU Loss",
            task="object_detection",
            domains=("cv",),
            task_names=("Object Detection",),
            metrics=("iou", "ap", "map"),
            primary_metric="map",
            primary_metric_higher_is_better=True,
            description="Intersection-over-Union bounding box localization loss (IoU / GIoU / CIoU).",
            reference_models=("yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"),
            reference_datasets=("COCO", "OnlyPlanes"),
        ),
        ObjectiveSpec(
            name="differentiable_kmeans",
            display_name="Differentiable k-Means (SSD)",
            task="clustering",
            domains=("rfml", "nlp"),
            task_names=("RF Fingerprinting", "Text Clustering"),
            metrics=("rand_index", "purity", "v_measure"),
            primary_metric="v_measure",
            primary_metric_higher_is_better=True,
            description="Soft sum-of-squared-distances (SSD) clustering loss over learned embeddings and centroids.",
            reference_models=("rf_vgg", "rf_resnet", "rf_lstm", "oracle", "bert"),
            reference_datasets=("ORACLE", "CLINC", "Banking77", "Massive", "Mtop"),
        ),
        ObjectiveSpec(
            name="normalized_cut",
            display_name="Normalized Cut",
            task="clustering",
            domains=("rfml", "nlp"),
            task_names=("RF Fingerprinting", "Text Clustering"),
            metrics=("rand_index", "purity", "v_measure"),
            primary_metric="v_measure",
            primary_metric_higher_is_better=True,
            description="Differentiable graph-based normalized cut loss over pairwise embedding affinities.",
            reference_models=("rf_vgg", "rf_resnet", "rf_lstm", "oracle", "bert"),
            reference_datasets=("ORACLE", "CLINC", "Banking77", "Massive", "Mtop"),
        ),
    )
}

OBJECTIVE_NAMES: tuple[str, ...] = tuple(OBJECTIVES)


def get_objective(name: str) -> ObjectiveSpec:
    """Look up an ``ObjectiveSpec`` by canonical name."""
    key = name.strip().lower()
    if key not in OBJECTIVES:
        raise KeyError(f"unknown objective {name!r}; known: {', '.join(OBJECTIVE_NAMES)}")
    return OBJECTIVES[key]


def list_objectives(*, domain: str | None = None, task: str | None = None) -> list[ObjectiveSpec]:
    """Filter cataloged objectives by optional domain and/or task."""
    if domain is not None and domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; known: {DOMAINS}")
    if task is not None and task not in TASKS:
        raise ValueError(f"unknown task {task!r}; known: {TASKS}")
    return [
        spec for spec in OBJECTIVES.values()
        if (domain is None or domain in spec.domains) and (task is None or spec.task == task)
    ]


def coverage_matrix() -> dict[str, dict[str, tuple[ObjectiveSpec, ...]]]:
    """Map ``task -> domain -> tuple[ObjectiveSpec, ...]`` across the catalog."""
    matrix: dict[str, dict[str, tuple[ObjectiveSpec, ...]]] = {}
    for task in TASKS:
        row: dict[str, tuple[ObjectiveSpec, ...]] = {}
        for domain in DOMAINS:
            matches = tuple(spec for spec in OBJECTIVES.values() if spec.task == task and domain in spec.domains)
            if matches:
                row[domain] = matches
        matrix[task] = row
    return matrix


def coverage_markdown() -> str:
    """Render the objective coverage matrix as a Markdown table."""
    lines = [
        "| Task | Domains | Objective Functions B(x) | Evaluation Metrics |",
        "|---|---|---|---|",
    ]
    for task in TASKS:
        specs = list_objectives(task=task)
        if not specs:
            continue
        domains = ", ".join(d.upper() for d in DOMAINS if any(d in s.domains for s in specs))
        names = "; ".join(s.display_name for s in specs)
        metrics: list[str] = []
        for s in specs:
            for m in s.metrics:
                if m not in metrics:
                    metrics.append(m)
        lines.append(f"| {task.replace('_', ' ').title()} | {domains} | {names} | {', '.join(metrics)} |")
    return "\n".join(lines)
