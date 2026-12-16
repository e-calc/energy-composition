"""Tests for ecalc.objectives: registry, lifecycle energy, B'(x; lambda, N), Pareto frontier,
JSON serialization, CLI commands, PyTorch losses, and task metrics.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from calculus_helpers import PLATFORM, operation_specification
from ecalc.calculus import (BACKWARD, FORWARD, Kernel, Pipeline, Sequential, Signature, SignatureDatabase,
                            StaticPower, pipeline_name)
from ecalc.command_line import main as cli_main
from ecalc.objectives import (
    DOMAINS,
    MODE_NORMALIZED,
    MODE_RAW,
    OBJECTIVES,
    TASKS,
    Candidate,
    LifecycleEnergy,
    ObjectiveStudy,
    TrainingStepSpec,
    TunableObjective,
    compose_lifecycle_energy,
    coverage_markdown,
    coverage_matrix,
    dump_study,
    get_objective,
    lifecycle_energy_from_database,
    list_objectives,
    load_study,
    pareto_frontier,
    rank_candidates,
    training_step_expression,
)


# ---- registry -----------------------------------------------------------------------------------

def test_registry_covers_all_tasks_domains_and_ten_objectives():
    assert len(OBJECTIVES) == 10
    assert set(DOMAINS) == {"rfml", "cv", "nlp"}
    assert set(TASKS) == {"classification", "regression", "object_detection", "clustering"}

    matrix = coverage_matrix()
    assert set(matrix["classification"]) == {"rfml", "cv", "nlp"}
    assert set(matrix["regression"]) == {"rfml"}
    assert set(matrix["object_detection"]) == {"cv"}
    assert set(matrix["clustering"]) == {"rfml", "nlp"}

    for spec in OBJECTIVES.values():
        assert get_objective(spec.name) == spec
        assert spec.primary_metric in spec.metrics

    assert len(list_objectives(task="classification")) == 3
    assert len(list_objectives(task="regression")) == 2
    assert len(list_objectives(task="object_detection")) == 3
    assert len(list_objectives(task="clustering")) == 2
    assert "Cross-Entropy" in coverage_markdown()
    assert "Normalized Cut" in coverage_markdown()


def test_registry_validation():
    with pytest.raises(KeyError):
        get_objective("nonexistent_loss")
    with pytest.raises(ValueError):
        list_objectives(domain="audio")
    with pytest.raises(ValueError):
        list_objectives(task="generation")


# ---- lifecycle energy and composition -----------------------------------------------------------

def _sample_database() -> SignatureDatabase:
    db = SignatureDatabase()
    db.add_static_power(StaticPower(PLATFORM, 90.0))

    fwd_k = operation_specification("add", ((32, 64), (32, 64)))
    bwd_k = operation_specification("cat", ((32, 64), (32, 64)))
    loss_k = operation_specification("split", ((32, 24),))
    opt_k = operation_specification("chunk", ((32, 64),))

    db.add_signature(Signature(fwd_k, PLATFORM, 0.002, 0.40))
    db.add_signature(Signature(bwd_k, PLATFORM, 0.004, 0.80))
    db.add_signature(Signature(loss_k, PLATFORM, 0.0005, 0.05))
    db.add_signature(Signature(opt_k, PLATFORM, 0.0005, 0.10))

    db.add_pipeline(Pipeline(
        pipeline_name("rf_vgg", 32, 1024, "module", FORWARD),
        Sequential((Kernel(fwd_k, "fwd"),)),
        {"model": "rf_vgg", "batch_size": 32, "input_size": 1024, "level": "module", "direction": FORWARD},
    ))
    db.add_pipeline(Pipeline(
        pipeline_name("rf_vgg", 32, 1024, "module", BACKWARD),
        Sequential((Kernel(bwd_k, "bwd"),)),
        {"model": "rf_vgg", "batch_size": 32, "input_size": 1024, "level": "module", "direction": BACKWARD},
    ))
    return db


def test_training_step_with_and_without_optional_loss_and_optimizer():
    db = _sample_database()
    fwd_expr = db.pipeline(pipeline_name("rf_vgg", 32, 1024, "module", FORWARD)).expression
    bwd_expr = db.pipeline(pipeline_name("rf_vgg", 32, 1024, "module", BACKWARD)).expression
    loss_expr = Kernel(operation_specification("split", ((32, 24),)), "loss")
    opt_expr = Kernel(operation_specification("chunk", ((32, 64),)), "opt")

    # Without loss / optimizer: E_step = 0.40 + 0.80 = 1.20 J
    e_base = lifecycle_energy_from_database(
        db, "rf_vgg", PLATFORM, train_batch_size=32, inference_batch_size=32, train_steps=100, input_size=1024
    )
    assert math.isclose(e_base.train_step_energy_joules, 1.20)
    assert math.isclose(e_base.train_energy_joules, 120.0)
    assert math.isclose(e_base.inference_energy_per_query_joules, 0.40 / 32)
    assert math.isclose(e_base.total_energy(3200), 120.0 + 40.0)

    # With loss + optimizer: E_step = 0.40 + 0.05 + 0.80 + 0.10 = 1.35 J
    e_full = lifecycle_energy_from_database(
        db,
        "rf_vgg",
        PLATFORM,
        train_batch_size=32,
        inference_batch_size=32,
        train_steps=100,
        input_size=1024,
        loss_expression=loss_expr,
        optimizer_expression=opt_expr,
    )
    assert math.isclose(e_full.train_step_energy_joules, 1.35)
    assert math.isclose(e_full.train_energy_joules, 135.0)
    assert math.isclose(e_full.inference_energy_per_query_joules, 0.40 / 32)

    # Direct compose_lifecycle_energy matches
    spec = TrainingStepSpec(forward=fwd_expr, backward=bwd_expr, loss=loss_expr, optimizer=opt_expr)
    assert spec.expression() == training_step_expression(fwd_expr, bwd_expr, loss=loss_expr, optimizer=opt_expr)
    e_direct = compose_lifecycle_energy(
        db,
        PLATFORM,
        db.static_power(PLATFORM),
        spec,
        fwd_expr,
        train_steps=100,
        train_batch_size=32,
        inference_batch_size=32,
    )
    assert e_direct == e_full

    # Named loss and optimizer pipeline resolution via objective= and optimizer=
    from ecalc.objectives import loss_pipeline_name, optimizer_pipeline_name

    db.add_pipeline(Pipeline(loss_pipeline_name("cross_entropy", 32, 1024, "step"), loss_expr))
    db.add_pipeline(Pipeline(optimizer_pipeline_name("adamw", "rf_vgg"), opt_expr))
    e_named = lifecycle_energy_from_database(
        db,
        "rf_vgg",
        PLATFORM,
        train_batch_size=32,
        inference_batch_size=32,
        train_steps=100,
        input_size=1024,
        objective="cross_entropy",
        optimizer="adamw",
    )
    assert e_named == e_full


# ---- tunable objective, scale crossover, and Pareto frontier ------------------------------------

def _make_candidate(name: str, loss: float, train_e: float, inf_per_q: float, acc: float) -> Candidate:
    energy = LifecycleEnergy(
        platform=PLATFORM,
        static_power_watts=90.0,
        train_step_energy_joules=train_e / 100.0,
        train_steps=100,
        train_batch_size=32,
        inference_batch_energy_joules=inf_per_q * 32,
        inference_batch_size=32,
    )
    return Candidate(
        name=name,
        model=name,
        objective="cross_entropy",
        loss_value=loss,
        energy=energy,
        metrics={"accuracy": acc},
    )


def test_deployment_scale_crossover_and_pareto_frontier():
    # cheap_train: low E_train (10 J), high E_inf (0.10 J/q), moderate loss (0.50)
    # cheap_inf:   high E_train (500 J), low E_inf (0.001 J/q), better loss (0.20)
    # dominated:   strictly worse in both energy and loss than cheap_train at small N and cheap_inf at large N
    c_train = _make_candidate("cheap_train", loss=0.50, train_e=10.0, inf_per_q=0.10, acc=0.80)
    c_inf = _make_candidate("cheap_inf", loss=0.20, train_e=500.0, inf_per_q=0.001, acc=0.95)
    c_dom = _make_candidate("dominated", loss=0.60, train_e=600.0, inf_per_q=0.20, acc=0.70)
    candidates = [c_train, c_inf, c_dom]

    # Small deployment scale N=10: E_total(c_train)=11 J, E_total(c_inf)=500.01 J -> both non-dominated, c_dom out.
    front_small = pareto_frontier(candidates, deployment_scale=10)
    assert [c.name for c in front_small] == ["cheap_train", "cheap_inf"]

    # Large deployment scale N=100_000: E_total(c_inf)=600 J < E_total(c_train)=10_010 J AND lower loss!
    # So c_inf strictly dominates c_train at large N!
    front_large = pareto_frontier(candidates, deployment_scale=100_000)
    assert [c.name for c in front_large] == ["cheap_inf"]

    # Metric-based Pareto frontier (higher accuracy is better)
    front_acc = pareto_frontier(candidates, deployment_scale=10, metric="accuracy")
    assert [c.name for c in front_acc] == ["cheap_train", "cheap_inf"]

    # Raw Eq. 6 ranking at N=10: lam=0 picks lowest loss (cheap_inf); high lam picks lowest energy (cheap_train)
    assert rank_candidates(candidates, lam=0.0, deployment_scale=10)[0].candidate.name == "cheap_inf"
    assert rank_candidates(candidates, lam=0.01, deployment_scale=10)[0].candidate.name == "cheap_train"

    # Normalized mode: lam=0 picks lowest loss, lam=1 picks lowest energy
    norm = TunableObjective.from_reference(c_dom, deployment_scale=10)
    assert rank_candidates(candidates, lam=0.0, deployment_scale=10, objective=norm)[0].candidate.name == "cheap_inf"
    assert rank_candidates(candidates, lam=1.0, deployment_scale=10, objective=norm)[0].candidate.name == "cheap_train"


def test_study_round_trip_and_cli(tmp_path: Path, capsys):
    c1 = _make_candidate("model_a", loss=0.45, train_e=20.0, inf_per_q=0.01, acc=0.85)
    c2 = _make_candidate("model_b", loss=0.25, train_e=100.0, inf_per_q=0.002, acc=0.92)
    study = ObjectiveStudy(
        name="rfml_ce_test",
        domain="rfml",
        task="classification",
        objective="cross_entropy",
        platform=PLATFORM,
        candidates=(c1, c2),
        metadata={"dataset": "synthetic_iq"},
    )
    path = dump_study(study, tmp_path / "study.json")
    loaded = load_study(path)
    assert loaded == study

    # CLI: list
    assert cli_main(["objectives", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 10

    # CLI: rank
    assert cli_main(["objectives", "rank", str(path), "--lambda", "0.5", "--scale", "1000", "--mode", "normalized", "--json"]) == 0
    ranked = json.loads(capsys.readouterr().out)
    assert len(ranked["ranking"]) == 2

    # CLI: frontier
    assert cli_main(["objectives", "frontier", str(path), "--scale", "1000", "--json"]) == 0
    frontier = json.loads(capsys.readouterr().out)
    assert len(frontier["frontier"]) == 2


# ---- PyTorch losses and metrics -----------------------------------------------------------------

def test_all_pytorch_losses_forward_and_backward():
    torch = pytest.importorskip("torch")
    from ecalc.objectives.losses import (
        CrossEntropyObjective,
        DETRLossObjective,
        DifferentiableKMeansObjective,
        HingeObjective,
        IoULossObjective,
        MAEObjective,
        MSEObjective,
        NormalizedCutObjective,
        TopKObjective,
        build_loss,
    )

    torch.manual_seed(0)

    # 1. Cross-entropy
    logits = torch.randn(16, 10, requires_grad=True)
    targets = torch.randint(0, 10, (16,))
    loss = build_loss("cross_entropy")(logits, targets)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None

    # 2. Hinge (multiclass + embedding)
    logits_h = torch.randn(16, 10, requires_grad=True)
    loss_h = HingeObjective(variant="multiclass")(logits_h, targets)
    loss_h.backward()
    assert torch.isfinite(loss_h) and logits_h.grad is not None

    emb = torch.randn(16, requires_grad=True)
    sign = torch.where(torch.rand(16) > 0.5, 1.0, -1.0)
    loss_he = HingeObjective(variant="embedding")(emb, sign)
    loss_he.backward()
    assert torch.isfinite(loss_he) and emb.grad is not None

    # 3. Top-K
    logits_tk = torch.randn(16, 10, requires_grad=True)
    loss_tk = TopKObjective(k=3, tau=1.0)(logits_tk, targets)
    loss_tk.backward()
    assert torch.isfinite(loss_tk) and loss_tk.item() >= 0.0 and logits_tk.grad is not None

    # 4 & 5. MSE & MAE
    preds = torch.randn(16, 2, requires_grad=True)
    reg_t = torch.randn(16, 2)
    for cls in (MSEObjective, MAEObjective):
        p = preds.detach().clone().requires_grad_(True)
        lv = cls()(p, reg_t)
        lv.backward()
        assert torch.isfinite(lv) and p.grad is not None

    # 6. Differentiable k-Means (SSD)
    z = torch.randn(24, 16, requires_grad=True)
    km = DifferentiableKMeansObjective(num_clusters=4, embedding_dim=16, temperature=0.5)
    loss_km = km(z)
    loss_km.backward()
    assert torch.isfinite(loss_km) and loss_km.item() >= 0.0 and z.grad is not None and km.centroids.grad is not None

    # 7. Normalized Cut (including degenerate constant embeddings -> finite gradients)
    z_nc = torch.randn(24, 16, requires_grad=True)
    assign_logits = torch.randn(24, 4, requires_grad=True)
    nc = NormalizedCutObjective(affinity="rbf", balance_weight=0.1)
    loss_nc = nc(z_nc, assign_logits)
    loss_nc.backward()
    assert torch.isfinite(loss_nc) and z_nc.grad is not None and assign_logits.grad is not None

    z_const = torch.ones(8, 4, requires_grad=True)
    s_const = torch.randn(8, 3, requires_grad=True)
    loss_const = nc(z_const, s_const)
    loss_const.backward()
    assert torch.isfinite(loss_const) and torch.isfinite(z_const.grad).all() and torch.isfinite(s_const.grad).all()

    # 8. IoU / GIoU / CIoU
    for variant in ("iou", "giou", "ciou"):
        b1 = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.4, 0.6, 0.3, 0.2]], requires_grad=True)
        b2 = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.45, 0.55, 0.25, 0.25]])
        lv = IoULossObjective(box_format="cxcywh", variant=variant)(b1, b2)
        lv.backward()
        assert torch.isfinite(lv) and b1.grad is not None
        # Identical boxes have zero loss
        b_same = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
        assert IoULossObjective(box_format="cxcywh", variant=variant)(b_same, b_same).item() < 1e-5

    # 9. DETR bipartite matching loss (including an image with 0 ground-truth boxes)
    detr = DETRLossObjective(num_classes=5)
    p_logits = torch.randn(2, 10, 6, requires_grad=True)
    p_boxes = torch.sigmoid(torch.randn(2, 10, 4)).detach().clone().requires_grad_(True)
    detr_targets = [
        {"labels": torch.tensor([1, 3]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.2, 0.3, 0.1, 0.1]])},
        {"labels": torch.empty(0, dtype=torch.long), "boxes": torch.empty(0, 4)},
    ]
    loss_detr, comps = detr(p_logits, p_boxes, detr_targets, return_components=True)
    loss_detr.backward()
    assert torch.isfinite(loss_detr) and p_logits.grad is not None and p_boxes.grad is not None
    assert set(comps) == {"cls_loss", "l1_loss", "giou_loss"}


def test_task_metrics():
    torch = pytest.importorskip("torch")
    from ecalc.objectives.metrics import (
        classification_metrics,
        clustering_metrics,
        detection_metrics,
        regression_metrics,
    )

    # Classification: perfect predictions
    logits = torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    targets = torch.tensor([0, 1, 2])
    cm = classification_metrics(logits, targets, top_k=2)
    assert cm["accuracy"] == 1.0 and cm["top_k"] == 1.0 and cm["f1"] == 1.0

    # Regression
    rm = regression_metrics(torch.tensor([1.0, 3.0]), torch.tensor([2.0, 5.0]))
    assert math.isclose(rm["mse"], 2.5) and math.isclose(rm["mae"], 1.5)

    # Clustering: permuted cluster IDs should still give perfect scores
    clm = clustering_metrics([0, 0, 1, 1, 2, 2], [2, 2, 0, 0, 1, 1])
    assert math.isclose(clm["rand_index"], 1.0)
    assert math.isclose(clm["purity"], 1.0)
    assert math.isclose(clm["v_measure"], 1.0)

    # Object detection: exact box match
    preds = [{"boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0]]), "scores": torch.tensor([0.9]), "labels": torch.tensor([1])}]
    gts = [{"boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0]]), "labels": torch.tensor([1])}]
    dm = detection_metrics(preds, gts)
    assert math.isclose(dm["iou"], 1.0, rel_tol=1e-5)
    assert math.isclose(dm["ap"], 1.0)
    assert math.isclose(dm["map"], 1.0)
