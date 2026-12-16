"""Tests for ecalc.predicates: first-order ES-ML predicates, combinators, affine scale-interval
dominance pruning, JSON round-trip serialization, and CLI integration.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from calculus_helpers import PLATFORM, operation_specification
from ecalc.calculus import Kernel, Parallel, Platform, Sequential, Signature, SignatureDatabase, StaticPower, evaluate
from ecalc.calculus.errors import SchemaVersionError
from ecalc.command_line import main as cli_main
from ecalc.objectives import Candidate, LifecycleEnergy, ObjectiveStudy, dump_study
from ecalc.predicates import (
    And,
    CompleteEstimate,
    DominatedAcrossScale,
    Dominates,
    FitsMemory,
    Implies,
    MeetsEnergyBudget,
    MeetsLatency,
    MeetsLossTarget,
    MeetsMetricTarget,
    NoNegativeDynamic,
    Not,
    Or,
    OverlapBeneficial,
    ParetoOptimal,
    PlatformCompatible,
    PredicateContext,
    WithinCompositionError,
    WithinPowerCap,
    dump_predicate,
    filter_candidates,
    load_predicate,
    predicate_from_dict,
    predicate_to_dict,
)


def _cand(
    name: str,
    *,
    loss: float,
    train_e: float,
    inf_per_q: float,
    acc: float,
    inf_batch_s: float = 0.01,
    memory_bytes: float = 4e9,
) -> Candidate:
    energy = LifecycleEnergy(
        platform=PLATFORM,
        static_power_watts=90.0,
        train_step_energy_joules=train_e / 100.0,
        train_steps=100,
        train_batch_size=32,
        inference_batch_energy_joules=inf_per_q * 32,
        inference_batch_size=32,
        train_step_time_seconds=0.05,
        inference_batch_time_seconds=inf_batch_s,
    )
    return Candidate(
        name=name,
        model=name,
        objective="cross_entropy",
        loss_value=loss,
        energy=energy,
        metrics={"accuracy": acc},
        config={"memory_bytes": memory_bytes},
    )


# ---- feasibility predicates & combinators -------------------------------------------------------

def test_feasibility_predicates_and_combinators():
    c = _cand("model_a", loss=0.35, train_e=100.0, inf_per_q=0.005, acc=0.88, inf_batch_s=0.002, memory_bytes=8e9)
    ctx = PredicateContext(candidate=c, platform=PLATFORM)

    assert FitsMemory(16e9).evaluate(ctx).satisfied
    assert not FitsMemory(4e9).evaluate(ctx).satisfied

    # Inference power = (0.005 * 32) / 0.002 = 80 W
    assert WithinPowerCap(100.0, stage="inference").evaluate(ctx).satisfied
    assert not WithinPowerCap(50.0, stage="inference").evaluate(ctx).satisfied

    assert MeetsLatency(0.005, stage="inference_batch").evaluate(ctx).satisfied
    assert not MeetsLatency(0.001, stage="inference_batch").evaluate(ctx).satisfied

    # E_total(10_000) = 100 + 50 = 150 J
    assert MeetsEnergyBudget(10_000, 200.0).evaluate(ctx).satisfied
    assert not MeetsEnergyBudget(10_000, 120.0).evaluate(ctx).satisfied

    assert MeetsMetricTarget("accuracy", 0.85, higher_is_better=True).evaluate(ctx).satisfied
    assert not MeetsMetricTarget("accuracy", 0.90, higher_is_better=True).evaluate(ctx).satisfied
    assert MeetsLossTarget(0.40).evaluate(ctx).satisfied

    # Combinators: &, |, ~, Implies
    combo = FitsMemory(16e9) & MeetsEnergyBudget(10_000, 200.0) & MeetsMetricTarget("accuracy", 0.85)
    res = combo.evaluate(ctx)
    assert res.satisfied and len(res.children) == 3

    disj = MeetsMetricTarget("accuracy", 0.95) | MeetsLossTarget(0.40)
    assert disj.evaluate(ctx).satisfied

    neg = ~FitsMemory(4e9)
    assert neg.evaluate(ctx).satisfied

    imp_true = Implies(FitsMemory(4e9), MeetsMetricTarget("accuracy", 0.99))  # false => false is true
    assert imp_true.evaluate(ctx).satisfied
    imp_false = Implies(FitsMemory(16e9), MeetsMetricTarget("accuracy", 0.99))  # true => false is false
    assert not imp_false.evaluate(ctx).satisfied


# ---- composition & validity predicates ----------------------------------------------------------

def test_composition_validity_predicates():
    db = SignatureDatabase()
    s = StaticPower(PLATFORM, 90.0)
    db.add_static_power(s)

    k1 = operation_specification("add", ((8, 64), (8, 64)))
    k2 = operation_specification("cat", ((8, 64), (8, 64)))
    k_low = operation_specification("chunk", ((8, 64),))
    k_missing = operation_specification("split", ((8, 64),))

    # k1, k2 draw > 90 W (positive dynamic energy); k_low draws 60 W (< 90 W -> negative dynamic energy)
    db.add_signature(Signature(k1, PLATFORM, 0.002, 0.40))
    db.add_signature(Signature(k2, PLATFORM, 0.003, 0.60))
    db.add_signature(Signature(k_low, PLATFORM, 0.002, 0.12))

    est_par = evaluate(Parallel((Kernel(k1), Kernel(k2))), db, PLATFORM)
    ctx_par = PredicateContext(estimate=est_par, static_power=s, measured_energy_joules=0.80)
    assert PlatformCompatible().evaluate(ctx_par).satisfied
    assert CompleteEstimate().evaluate(ctx_par).satisfied
    assert NoNegativeDynamic().evaluate(ctx_par).satisfied
    # Overlap saves 90 * 0.002 = 0.18 J; predicted energy = 1.00 - 0.18 = 0.82 J -> 2.5% error vs 0.80 J
    assert OverlapBeneficial(min_saving_joules=0.10).evaluate(ctx_par).satisfied
    assert WithinCompositionError(0.05).evaluate(ctx_par).satisfied
    assert not WithinCompositionError(0.01).evaluate(ctx_par).satisfied

    # Sequential has zero overlap saving
    est_seq = evaluate(Sequential((Kernel(k1), Kernel(k2))), db, PLATFORM)
    assert not OverlapBeneficial().evaluate(PredicateContext(estimate=est_seq, static_power=s)).satisfied

    # Overlapped kernel with negative dynamic energy fails NoNegativeDynamic and OverlapBeneficial
    est_neg = evaluate(Parallel((Kernel(k1), Kernel(k_low))), db, PLATFORM)
    ctx_neg = PredicateContext(estimate=est_neg, static_power=s)
    assert not NoNegativeDynamic().evaluate(ctx_neg).satisfied
    assert not OverlapBeneficial().evaluate(ctx_neg).satisfied

    # Missing kernel fails CompleteEstimate
    est_inc = evaluate(Sequential((Kernel(k1), Kernel(k_missing))), db, PLATFORM, on_missing="report")
    assert not CompleteEstimate().evaluate(PredicateContext(estimate=est_inc)).satisfied

    # Platform incompatibility
    other_plat = Platform("RTX_5090", "default")
    assert not PlatformCompatible().evaluate(PredicateContext(platform=PLATFORM, other_platform=other_plat)).satisfied


# ---- dominance & affine scale-interval pruning --------------------------------------------------

def test_dominance_and_scale_interval_pruning():
    # a: cheap training, expensive inference, moderate accuracy
    # b: expensive training, cheap inference, high accuracy
    # c: strictly worse than a at small N and strictly worse than b at all N -> dominated by b at large N,
    #    and strictly worse than d? Let's make d strictly dominated by a across ALL N in [0, 1e6].
    a = _cand("a_low_train", loss=0.40, train_e=50.0, inf_per_q=0.010, acc=0.82)
    b = _cand("b_low_inf", loss=0.20, train_e=500.0, inf_per_q=0.001, acc=0.94)
    d = _cand("d_always_dominated", loss=0.50, train_e=100.0, inf_per_q=0.020, acc=0.75)
    pool = (a, b, d)

    # Pairwise Dominates
    assert Dominates(1_000).evaluate(PredicateContext(candidate=a, other_candidate=d)).satisfied
    assert not Dominates(1_000).evaluate(PredicateContext(candidate=a, other_candidate=b)).satisfied
    assert Dominates(100_000).evaluate(PredicateContext(candidate=b, other_candidate=a)).satisfied

    # ParetoOptimal at N=1_000: a and b non-dominated, d pruned
    assert ParetoOptimal(1_000).evaluate(PredicateContext(candidate=a, candidates=pool)).satisfied
    assert ParetoOptimal(1_000).evaluate(PredicateContext(candidate=b, candidates=pool)).satisfied
    assert not ParetoOptimal(1_000).evaluate(PredicateContext(candidate=d, candidates=pool)).satisfied

    # Affine scale-interval dominance across N in [0, 1_000_000]:
    # d is dominated by a at BOTH N=0 and N=1_000_000, so provably dominated for every N in [0, 1e6].
    # Neither a nor b is dominated across the full interval [0, 1e6] (a wins small N, b wins large N).
    prune_rule = ~DominatedAcrossScale(0.0, 1_000_000.0)
    kept, pruned = filter_candidates(pool, prune_rule)
    assert [c.name for c in kept] == ["a_low_train", "b_low_inf"]
    assert [c.name for c, _ in pruned] == ["d_always_dominated"]
    assert "a_low_train" in pruned[0][1].children[0].reason


# ---- serialization & CLI ------------------------------------------------------------------------

def test_predicate_serialization_round_trip_and_cli(tmp_path: Path, capsys):
    pred = (
        FitsMemory(16e9)
        & MeetsEnergyBudget(100_000, 1_000.0)
        & MeetsMetricTarget("accuracy", 0.80, higher_is_better=True)
        & ~DominatedAcrossScale(1_000, 1_000_000, metric="accuracy")
        & Implies(WithinPowerCap(200.0), MeetsLatency(0.05))
    )
    doc = predicate_to_dict(pred)
    assert predicate_from_dict(doc) == pred

    p_path = dump_predicate(pred, tmp_path / "policy.json")
    assert load_predicate(p_path) == pred

    with pytest.raises(SchemaVersionError):
        predicate_from_dict({"schema": "ecalc.predicate/999", "predicate": "complete_estimate"})

    # CLI check on a saved study
    a = _cand("a_fast", loss=0.40, train_e=50.0, inf_per_q=0.002, acc=0.84)
    b = _cand("b_best", loss=0.20, train_e=200.0, inf_per_q=0.004, acc=0.92)
    c = _cand("c_dom", loss=0.50, train_e=300.0, inf_per_q=0.010, acc=0.70)
    study = ObjectiveStudy("test_study", "rfml", "classification", "cross_entropy", PLATFORM, (a, b, c))
    study_path = dump_study(study, tmp_path / "study.json")
    dumped_pred = tmp_path / "exported_pred.json"

    rc = cli_main([
        "predicates", "check", str(study_path),
        "--scale", "100000",
        "--max-joules", "800",
        "--metric", "accuracy",
        "--min-metric", "0.80",
        "--prune-scale-range", "1000", "1000000",
        "--dump-predicate", str(dumped_pred),
        "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kept"] == ["a_fast", "b_best"]
    assert [p["candidate"] for p in out["pruned"]] == ["c_dom"]
    assert load_predicate(dumped_pred) is not None
