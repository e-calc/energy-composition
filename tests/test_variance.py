"""Tests for optional measurement variance propagation through the energy calculus, serialization,
SQLite store bridge, CLI reporting, and lifecycle energy composition.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from calculus_helpers import PLATFORM, operation_specification
from ecalc import db as ecalc_db
from ecalc.calculus import (
    BACKWARD,
    FORWARD,
    ZERO,
    Cost,
    Kernel,
    Parallel,
    Pipeline,
    Sequential,
    Signature,
    SignatureDatabase,
    StaticPower,
    dump,
    evaluate,
    load,
    parallel,
    pipeline_name,
    sequential,
)
from ecalc.command_line import summarize
from ecalc.objectives import lifecycle_energy_from_database


def test_cost_variance_laws():
    a = Cost(0.002, 0.40, time_variance_seconds2=1e-10, energy_variance_joules2=0.0009)  # std = 0.03 J
    b = Cost(0.003, 0.60, time_variance_seconds2=4e-10, energy_variance_joules2=0.0016)  # std = 0.04 J
    c = Cost(0.001, 0.25, time_variance_seconds2=2e-10, energy_variance_joules2=0.0025)  # std = 0.05 J
    no_var = Cost(0.002, 0.30)

    # Identity with ZERO preserves variance and None alike
    assert sequential(a, ZERO) == a
    assert parallel(a, ZERO) == a
    assert sequential(no_var, ZERO) == no_var
    assert parallel(no_var, ZERO) == no_var
    assert sequential() == ZERO and parallel() == ZERO

    # Variance additivity under both sequential and parallel (3-4-5 triangle -> std = 0.05 J)
    seq_ab = sequential(a, b)
    par_ab = parallel(a, b)
    assert math.isclose(seq_ab.energy_variance_joules2, 0.0025)
    assert math.isclose(seq_ab.energy_std_joules, 0.05)
    assert math.isclose(par_ab.energy_variance_joules2, 0.0025)
    assert math.isclose(par_ab.energy_std_joules, 0.05)
    assert math.isclose(seq_ab.time_variance_seconds2, 5e-10)
    assert math.isclose(par_ab.time_variance_seconds2, 5e-10)

    # Commutativity and associativity
    assert sequential(a, b) == sequential(b, a)
    assert parallel(a, b) == parallel(b, a)
    # Exact associativity on dyadic (binary-exact) variances
    da = Cost(0.125, 0.5, time_variance_seconds2=2**-20, energy_variance_joules2=2**-10)
    db = Cost(0.25, 0.75, time_variance_seconds2=2**-18, energy_variance_joules2=2**-9)
    dc = Cost(0.0625, 0.25, time_variance_seconds2=2**-19, energy_variance_joules2=2**-8)
    assert sequential(sequential(da, db), dc) == sequential(da, sequential(db, dc))
    assert parallel(parallel(da, db), dc) == parallel(da, parallel(db, dc))

    # Confidence interval
    lo, hi = par_ab.energy_confidence_interval(90.0, z=2.0)
    expected_mean = par_ab.energy(90.0)
    assert math.isclose(lo, expected_mean - 0.10)
    assert math.isclose(hi, expected_mean + 0.10)
    assert no_var.energy_confidence_interval(90.0) is None

    # Honest missingness: mixing a non-zero member without variance yields None
    assert sequential(a, no_var).energy_variance_joules2 is None
    assert parallel(a, no_var).energy_variance_joules2 is None


def test_signature_estimate_serialization_and_cli_summary(tmp_path: Path):
    k1 = operation_specification("add", ((8, 32), (8, 32)))
    k2 = operation_specification("cat", ((8, 32), (8, 32)))
    s1 = Signature(k1, PLATFORM, 0.002, 0.40, time_std_seconds=1e-5, energy_std_joules=0.003)
    s2 = Signature(k2, PLATFORM, 0.003, 0.60, time_std_seconds=2e-5, energy_std_joules=0.004)
    sp = StaticPower(PLATFORM, 90.0)

    # Single-signature round-trip
    sig_path = dump(s1, tmp_path / "sig.json")
    assert load(sig_path) == s1
    raw = json.loads(sig_path.read_text())
    assert raw["energy_std_joules"] == 0.003 and raw["time_std_seconds"] == 1e-5

    # Signature without std omits std fields (backwards compatible)
    s_plain = Signature(k1, PLATFORM, 0.002, 0.40)
    plain_raw = json.loads(dump(s_plain, tmp_path / "plain.json").read_text())
    assert "energy_std_joules" not in plain_raw and "time_std_seconds" not in plain_raw

    # Database round-trip + evaluate + confidence interval + CLI summary
    db = SignatureDatabase()
    db.add_static_power(sp)
    db.add_signature(s1)
    db.add_signature(s2)
    db_path = dump(db, tmp_path / "db.jsonl")
    reloaded = load(db_path)
    assert reloaded == db

    est = evaluate(Parallel((Kernel(k1), Kernel(k2))), reloaded, PLATFORM)
    assert math.isclose(est.energy_std_joules, 0.005)
    assert math.isclose(est.time_std_seconds, math.hypot(1e-5, 2e-5))
    lo, hi = est.energy_confidence_interval(sp, z=1.96)
    mean = est.energy(sp)
    assert math.isclose(lo, mean - 1.96 * 0.005)
    assert math.isclose(hi, mean + 1.96 * 0.005)

    summary = summarize(est, sp)
    assert math.isclose(summary["energy_std_joules"], 0.005)
    assert math.isclose(summary["time_std_seconds"], math.hypot(1e-5, 2e-5))


def test_sqlite_bridge_preserves_std(tmp_path: Path):
    conn = ecalc_db.connect(tmp_path / "store.sqlite")
    k1 = operation_specification("add", ((4, 16), (4, 16)))
    ecalc_db.upsert_kernel(conn, {
        "kernel_key": k1.key,
        "gpu_name": PLATFORM.gpu_name,
        "freq_label": PLATFORM.frequency_label,
        "dtype": "fp32",
        "kernel_type": "op:add",
        "short_desc": k1.description,
        "signature_json": json.dumps(k1.signature, sort_keys=True),
        "energy_j": 0.25,
        "time_s": 0.001,
        "energy_std_j": 0.002,
        "time_std_s": 5e-6,
    })
    db = ecalc_db.signature_database(conn)
    sig = db.lookup(k1, PLATFORM)
    assert sig is not None
    assert math.isclose(sig.energy_std_joules, 0.002)
    assert math.isclose(sig.time_std_seconds, 5e-6)


def test_lifecycle_energy_variance_propagation():
    k_fwd = operation_specification("add", ((32, 64), (32, 64)))
    k_bwd = operation_specification("cat", ((32, 64), (32, 64)))
    db = SignatureDatabase()
    db.add_static_power(StaticPower(PLATFORM, 90.0))
    db.add_signature(Signature(k_fwd, PLATFORM, 0.002, 0.40, energy_std_joules=0.003))
    db.add_signature(Signature(k_bwd, PLATFORM, 0.004, 0.80, energy_std_joules=0.004))
    db.add_pipeline(Pipeline(pipeline_name("rf_vgg", 32, 1024, "module", FORWARD), Sequential((Kernel(k_fwd),))))
    db.add_pipeline(Pipeline(pipeline_name("rf_vgg", 32, 1024, "module", BACKWARD), Sequential((Kernel(k_bwd),))))

    le = lifecycle_energy_from_database(
        db, "rf_vgg", PLATFORM, train_batch_size=32, inference_batch_size=32, train_steps=100, input_size=1024
    )
    assert math.isclose(le.train_step_energy_std_joules, 0.005)
    assert math.isclose(le.train_energy_std_joules, 10.0 * 0.005)  # sqrt(100) * 0.005 = 0.05
    assert math.isclose(le.inference_batch_energy_std_joules, 0.003)

    # At N = 3200 (100 inference batches): total var = 100*(0.005^2) + 100*(0.003^2) = 0.0034
    expected_std = math.sqrt(100 * 0.005**2 + 100 * 0.003**2)
    assert math.isclose(le.total_energy_std(3200), expected_std)
    lo, hi = le.total_energy_confidence_interval(3200, z=2.0)
    assert math.isclose(lo, le.total_energy(3200) - 2.0 * expected_std)
    assert math.isclose(hi, le.total_energy(3200) + 2.0 * expected_std)

    # Serialization round-trip preserves std fields
    from ecalc.objectives import LifecycleEnergy

    assert LifecycleEnergy.from_dict(le.to_dict()) == le
