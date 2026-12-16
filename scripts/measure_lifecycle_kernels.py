#!/usr/bin/env python3
"""Measure loss kernels (all 10 objectives) and optimizer step kernels on a CUDA GPU with Zeus,
store them as standard ``ecalc`` signatures & pipelines in ``data/signature_database.jsonl``, and
validate composed training steps against end-to-end training-step measurements.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

from ecalc.calculus import (
    BACKWARD,
    FORWARD,
    Kernel,
    KernelSpecification,
    Pipeline,
    Platform,
    Sequential,
    Signature,
    dump,
    evaluate,
    load,
)
from ecalc.capture import capture
from ecalc.config import MeasureConfig, SIG_VERSION
from ecalc.gpu import gpu_name, nvml_handle_for_torch_device, persistence_mode_on
from ecalc.measure import make_monitor, measure_callable, measure_kernel
from ecalc.models import YOLO26, load_model, model_input, set_precision
from ecalc.objectives import (
    TrainingStepSpec,
    loss_pipeline_name,
    optimizer_pipeline_name,
)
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
    YOLO26LossObjective,
)
from ecalc.rfml import FRAME_LEN, RFML
from ecalc.signature import backward_signature, op_signature


def _measure_pair(
    fwd_fn: Callable[[], Tensor],
    wrt: list[Tensor],
    monitor,
    handle,
    cfg: MeasureConfig,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Measure isolated forward and retained-graph backward of a scalar loss callable."""
    def run_fwd() -> None:
        with torch.inference_mode():
            fwd_fn()

    med_fwd, _ = measure_callable(run_fwd, monitor, handle, cfg)

    with torch.enable_grad():
        loss = fwd_fn()
    grad_out = torch.ones_like(loss)

    def run_bwd() -> None:
        torch.autograd.grad((loss,), wrt, (grad_out,), retain_graph=True, allow_unused=True)

    med_bwd, _ = measure_callable(run_bwd, monitor, handle, cfg)
    del loss
    torch.cuda.empty_cache()
    return (med_fwd.time_s, med_fwd.energy_j), (med_bwd.time_s, med_bwd.energy_j)


def _add_loss_pipelines(
    database,
    platform: Platform,
    objective: str,
    batch_size: int,
    input_size: int,
    fwd_spec: KernelSpecification,
    bwd_spec: KernelSpecification,
    fwd_te: tuple[float, float],
    bwd_te: tuple[float, float],
) -> None:
    database.add_signature(Signature(fwd_spec, platform, fwd_te[0], fwd_te[1]))
    database.add_signature(Signature(bwd_spec, platform, bwd_te[0], bwd_te[1]))

    fwd_node = Kernel(fwd_spec, f"{objective}_forward")
    bwd_node = Kernel(bwd_spec, f"{objective}_backward")
    attrs = {"objective": objective, "batch_size": batch_size, "input_size": input_size}
    database.add_pipeline(Pipeline(loss_pipeline_name(objective, batch_size, input_size, FORWARD), fwd_node, {**attrs, "stage": FORWARD}))
    database.add_pipeline(Pipeline(loss_pipeline_name(objective, batch_size, input_size, BACKWARD), bwd_node, {**attrs, "stage": BACKWARD}))
    database.add_pipeline(Pipeline(loss_pipeline_name(objective, batch_size, input_size, "step"), Sequential((fwd_node, bwd_node), name=f"{objective}_step"), {**attrs, "stage": "step"}))


def measure_all_losses(database, platform: Platform, monitor, handle, cfg: MeasureConfig, weights_dir: Path) -> list[dict]:
    """Measure all 10 objective functions (forward + backward) at their workload batch sizes."""
    device = torch.device("cuda")
    records: list[dict] = []
    torch.manual_seed(0)

    # 1. RFML losses at batch sizes 32 and 256 (input_size=1024)
    num_classes = 8
    embed_dim = 128
    for bs in (32, 256):
        logits = torch.randn(bs, num_classes, device=device, requires_grad=True)
        cls_targets = torch.randint(0, num_classes, (bs,), device=device)
        reg_preds = torch.randn(bs, 2, device=device, requires_grad=True)
        reg_targets = torch.randn(bs, 2, device=device)
        embeds = torch.randn(bs, embed_dim, device=device, requires_grad=True)
        assign_scores = torch.randn(bs, num_classes, device=device, requires_grad=True)

        km_mod = DifferentiableKMeansObjective(num_clusters=num_classes, embedding_dim=embed_dim, temperature=0.1).to(device)
        nc_mod = NormalizedCutObjective(affinity="cosine", from_logits=True, balance_weight=1.0).to(device)

        rfml_cases: list[tuple[str, Callable[[], Tensor], list[Tensor], list[Tensor]]] = [
            ("cross_entropy", lambda: CrossEntropyObjective()(logits, cls_targets), [logits], [logits, cls_targets]),
            ("hinge", lambda: HingeObjective(variant="multiclass")(logits, cls_targets), [logits], [logits, cls_targets]),
            ("top_k", lambda: TopKObjective(k=3, tau=1.0)(logits, cls_targets), [logits], [logits, cls_targets]),
            ("mse", lambda: MSEObjective()(reg_preds, reg_targets), [reg_preds], [reg_preds, reg_targets]),
            ("mae", lambda: MAEObjective()(reg_preds, reg_targets), [reg_preds], [reg_preds, reg_targets]),
            ("differentiable_kmeans", lambda: km_mod(embeds), [embeds, km_mod.centroids], [embeds]),
            ("normalized_cut", lambda: nc_mod(embeds, assign_scores), [embeds, assign_scores], [embeds, assign_scores]),
        ]

        for obj_name, fn, wrt, sig_tensors in rfml_cases:
            fwd_te, bwd_te = _measure_pair(fn, wrt, monitor, handle, cfg)
            sig_dict = op_signature(f"loss:{obj_name}", sig_tensors, [], {"batch_size": bs, "input_size": FRAME_LEN})
            fwd_spec = KernelSpecification.from_signature(sig_dict)
            bwd_spec = KernelSpecification.from_signature(backward_signature(sig_dict, input_gradient=True))
            _add_loss_pipelines(database, platform, obj_name, bs, FRAME_LEN, fwd_spec, bwd_spec, fwd_te, bwd_te)
            step_mj = (fwd_te[1] + bwd_te[1]) * 1e3
            print(f"  [loss] {obj_name:22} bs={bs:<3} fwd={fwd_te[1]*1e3:7.3f} mJ ({fwd_te[0]*1e6:7.1f} us) "
                  f"bwd={bwd_te[1]*1e3:7.3f} mJ ({bwd_te[0]*1e6:7.1f} us) | step={step_mj:7.3f} mJ")
            records.append({"objective": obj_name, "batch_size": bs, "input_size": FRAME_LEN,
                            "fwd_j": fwd_te[1], "fwd_s": fwd_te[0], "bwd_j": bwd_te[1], "bwd_s": bwd_te[0]})

    # 2. CV Object Detection losses at batch sizes 1 and 8 (input_size=640)
    from ultralytics.nn.tasks import load_checkpoint

    yolo_model, _ = load_checkpoint(str(weights_dir / "yolo26n.pt"), device=device, fuse=False)
    yolo_crit = YOLO26LossObjective(yolo_model)
    yolo_model.train()
    detr_crit = DETRLossObjective(num_classes=80).to(device)

    for bs in (1, 8):
        # 2a. YOLO26 loss on real YOLO26n train-mode head outputs (5 boxes per image)
        x_img = torch.randn(bs, 3, 640, 640, device=device)
        with torch.no_grad():
            raw_out = yolo_model(x_img)

        def _clone_tree(obj, requires_grad: bool):
            if isinstance(obj, Tensor):
                return obj.detach().clone().requires_grad_(requires_grad)
            if isinstance(obj, dict):
                return {k: _clone_tree(v, requires_grad) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_clone_tree(v, requires_grad) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_clone_tree(v, requires_grad) for v in obj)
            return obj

        def _leaf_tensors(obj) -> list[Tensor]:
            if isinstance(obj, Tensor):
                return [obj]
            if isinstance(obj, dict):
                return [t for v in obj.values() for t in _leaf_tensors(v)]
            if isinstance(obj, (list, tuple)):
                return [t for v in obj for t in _leaf_tensors(v)]
            return []

        n_gt = 5
        batch_idx = torch.arange(bs, device=device, dtype=torch.float32).repeat_interleave(n_gt)
        cls_t = torch.randint(0, 80, (bs * n_gt, 1), device=device).float()
        box_t = torch.rand(bs * n_gt, 4, device=device) * 0.4 + 0.3
        yolo_batch = {"batch_idx": batch_idx, "cls": cls_t, "bboxes": box_t}

        raw_fwd_in = _clone_tree(raw_out, False)
        med_yf, _ = measure_callable(lambda: yolo_crit(raw_fwd_in, yolo_batch), monitor, handle, cfg)
        raw_bwd_in = _clone_tree(raw_out, True)
        with torch.enable_grad():
            y_loss = yolo_crit(raw_bwd_in, yolo_batch)
        y_wrt = _leaf_tensors(raw_bwd_in)
        y_grad = torch.ones_like(y_loss)
        med_yb, _ = measure_callable(
            lambda: torch.autograd.grad((y_loss,), y_wrt, (y_grad,), retain_graph=True, allow_unused=True),
            monitor, handle, cfg,
        )
        del y_loss
        sig_yolo = op_signature("loss:yolo26_loss", _leaf_tensors(raw_fwd_in)[:3], [], {"batch_size": bs, "input_size": 640, "n_gt_per_img": n_gt})
        _add_loss_pipelines(
            database, platform, "yolo26_loss", bs, 640,
            KernelSpecification.from_signature(sig_yolo),
            KernelSpecification.from_signature(backward_signature(sig_yolo, input_gradient=True)),
            (med_yf.time_s, med_yf.energy_j), (med_yb.time_s, med_yb.energy_j),
        )
        print(f"  [loss] {'yolo26_loss':22} bs={bs:<3} fwd={med_yf.energy_j*1e3:7.3f} mJ ({med_yf.time_s*1e6:7.1f} us) "
              f"bwd={med_yb.energy_j*1e3:7.3f} mJ ({med_yb.time_s*1e6:7.1f} us) | step={(med_yf.energy_j+med_yb.energy_j)*1e3:7.3f} mJ")
        records.append({"objective": "yolo26_loss", "batch_size": bs, "input_size": 640,
                        "fwd_j": med_yf.energy_j, "fwd_s": med_yf.time_s, "bwd_j": med_yb.energy_j, "bwd_s": med_yb.time_s})

        # 2b. IoU loss (aligned predicted & target boxes for matched anchors, ~10 per image)
        b_pred = (torch.rand(bs * 10, 4, device=device) * 0.4 + 0.3).requires_grad_(True)
        b_tgt = torch.rand(bs * 10, 4, device=device) * 0.4 + 0.3
        iou_mod = IoULossObjective(box_format="cxcywh", variant="ciou")
        fwd_te, bwd_te = _measure_pair(lambda: iou_mod(b_pred, b_tgt), [b_pred], monitor, handle, cfg)
        sig_iou = op_signature("loss:iou_loss", [b_pred, b_tgt], [], {"batch_size": bs, "input_size": 640, "variant": "ciou"})
        _add_loss_pipelines(
            database, platform, "iou_loss", bs, 640,
            KernelSpecification.from_signature(sig_iou),
            KernelSpecification.from_signature(backward_signature(sig_iou, input_gradient=True)),
            fwd_te, bwd_te,
        )
        print(f"  [loss] {'iou_loss':22} bs={bs:<3} fwd={fwd_te[1]*1e3:7.3f} mJ ({fwd_te[0]*1e6:7.1f} us) "
              f"bwd={bwd_te[1]*1e3:7.3f} mJ ({bwd_te[0]*1e6:7.1f} us) | step={(fwd_te[1]+bwd_te[1])*1e3:7.3f} mJ")
        records.append({"objective": "iou_loss", "batch_size": bs, "input_size": 640,
                        "fwd_j": fwd_te[1], "fwd_s": fwd_te[0], "bwd_j": bwd_te[1], "bwd_s": bwd_te[0]})

        # 2c. DETR bipartite matching loss (100 queries, 80 classes, 5 targets/image)
        d_logits = torch.randn(bs, 100, 81, device=device, requires_grad=True)
        d_boxes = (torch.rand(bs, 100, 4, device=device) * 0.4 + 0.3).requires_grad_(True)
        d_targets = [
            {"labels": torch.randint(0, 80, (n_gt,), device=device), "boxes": torch.rand(n_gt, 4, device=device) * 0.4 + 0.3}
            for _ in range(bs)
        ]
        fwd_te, bwd_te = _measure_pair(lambda: detr_crit(d_logits, d_boxes, d_targets), [d_logits, d_boxes], monitor, handle, cfg)
        sig_detr = op_signature("loss:detr_loss", [d_logits, d_boxes], [], {"batch_size": bs, "input_size": 640, "queries": 100, "classes": 80})
        _add_loss_pipelines(
            database, platform, "detr_loss", bs, 640,
            KernelSpecification.from_signature(sig_detr),
            KernelSpecification.from_signature(backward_signature(sig_detr, input_gradient=True)),
            fwd_te, bwd_te,
        )
        print(f"  [loss] {'detr_loss':22} bs={bs:<3} fwd={fwd_te[1]*1e3:7.3f} mJ ({fwd_te[0]*1e6:7.1f} us) "
              f"bwd={bwd_te[1]*1e3:7.3f} mJ ({bwd_te[0]*1e6:7.1f} us) | step={(fwd_te[1]+bwd_te[1])*1e3:7.3f} mJ")
        records.append({"objective": "detr_loss", "batch_size": bs, "input_size": 640,
                        "fwd_j": fwd_te[1], "fwd_s": fwd_te[0], "bwd_j": bwd_te[1], "bwd_s": bwd_te[0]})

    return records


def measure_optimizers(database, platform: Platform, monitor, handle, cfg: MeasureConfig, weights_dir: Path) -> list[dict]:
    """Measure isolated AdamW optimizer step energy for RFML and YOLO26 models."""
    from ultralytics.nn.tasks import load_checkpoint

    device = torch.device("cuda")
    records: list[dict] = []

    def _measure_adamw(model_name: str, model: nn.Module) -> None:
        model = model.to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        n_params = sum(p.numel() for p in params)
        opt = torch.optim.AdamW(params, lr=1e-4)
        for p in params:
            p.grad = torch.randn_like(p) * 1e-3
        # Warm up AdamW state buffers (exp_avg, exp_avg_sq) once before timing.
        opt.step()
        med, _ = measure_callable(opt.step, monitor, handle, cfg)
        sig = {
            "sig_version": SIG_VERSION,
            "op": {"name": "optimizer:adamw", "args": [], "kwargs": {"model": model_name, "n_params": n_params, "n_tensors": len(params)}},
            "input": {"kind": "tensor", "shape": [n_params], "dtype": "float32"},
        }
        spec = KernelSpecification.from_signature(sig)
        database.add_signature(Signature(spec, platform, med.time_s, med.energy_j))
        pipe = Pipeline(
            optimizer_pipeline_name("adamw", model_name),
            Kernel(spec, f"adamw_{model_name}"),
            {"optimizer": "adamw", "model": model_name, "n_params": n_params},
        )
        database.add_pipeline(pipe)
        print(f"  [opt ] adamw/{model_name:10} ({n_params:>10,} params): {med.energy_j*1e3:7.3f} mJ ({med.time_s*1e6:7.1f} us)")
        records.append({"optimizer": "adamw", "model": model_name, "n_params": n_params, "energy_j": med.energy_j, "time_s": med.time_s})
        del opt, model
        torch.cuda.empty_cache()

    for m_name, ctor in RFML.items():
        _measure_adamw(m_name, ctor())

    for m_name in YOLO26:
        m, _ = load_checkpoint(str(weights_dir / f"{m_name}.pt"), device=device, fuse=False)
        for p in m.parameters():
            p.requires_grad_(True)
        _measure_adamw(m_name, m)

    return records


def validate_e2e_training_steps(database, platform: Platform, monitor, handle, cfg: MeasureConfig) -> list[dict]:
    """Compare composed ``E_fwd + E_loss + E_bwd + E_opt`` against whole measured RFML training steps."""
    device = torch.device("cuda")
    static_power = database.static_power(platform)
    results: list[dict] = []
    print("\n[Validation] Composed training step vs measured end-to-end training step (A40):")

    for model_name in ("rf_vgg", "rf_resnet", "rf_lstm"):
        for bs in (32, 256):
            model = RFML[model_name]().to(device).train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            loss_fn = CrossEntropyObjective()
            shape = (bs, FRAME_LEN, 2) if model_name == "rf_lstm" else (bs, 2, FRAME_LEN)
            x = torch.randn(shape, device=device)
            y = torch.randint(0, 24, (bs,), device=device)

            def full_step() -> None:
                opt.zero_grad(set_to_none=True)
                out = model(x)
                loss = loss_fn(out, y)
                loss.backward()
                opt.step()

            # Initialize AdamW moments
            full_step()
            med, _ = measure_callable(full_step, monitor, handle, cfg)

            fwd_p = database.pipeline(f"{model_name}/batch_size={bs}/input_size={FRAME_LEN}/module/forward")
            bwd_p = database.pipeline(f"{model_name}/batch_size={bs}/input_size={FRAME_LEN}/module/backward")
            loss_p = database.pipeline(loss_pipeline_name("cross_entropy", bs, FRAME_LEN, "step"))
            opt_p = database.pipeline(optimizer_pipeline_name("adamw", model_name))
            assert fwd_p and bwd_p and loss_p and opt_p

            step_no_lo = evaluate(TrainingStepSpec(fwd_p.expression, bwd_p.expression).expression(), database, platform)
            step_full = evaluate(
                TrainingStepSpec(fwd_p.expression, bwd_p.expression, loss=loss_p.expression, optimizer=opt_p.expression).expression(),
                database,
                platform,
            )
            e_no_lo = step_no_lo.energy(static_power)
            e_full = step_full.energy(static_power)
            e_meas = med.energy_j
            err_no_lo = (e_no_lo / e_meas - 1.0) * 100.0
            err_full = (e_full / e_meas - 1.0) * 100.0
            print(
                f"  {model_name:10} bs={bs:<3} | meas={e_meas*1e3:8.2f} mJ | "
                f"fwd+bwd={e_no_lo*1e3:8.2f} mJ ({err_no_lo:+5.1f}%) | "
                f"fwd+loss+bwd+opt={e_full*1e3:8.2f} mJ ({err_full:+5.1f}%)"
            )
            results.append({
                "model": model_name,
                "batch_size": bs,
                "measured_step_j": e_meas,
                "measured_step_s": med.time_s,
                "composed_fwd_bwd_j": e_no_lo,
                "composed_full_j": e_full,
                "error_fwd_bwd_pct": err_no_lo,
                "error_full_pct": err_full,
            })
            del opt, model
            torch.cuda.empty_cache()

    return results


def refresh_rfml_kernels(
    database,
    platform: Platform,
    monitor,
    handle,
    cfg: MeasureConfig,
    gpu: str,
) -> list[dict]:
    """Re-measure recurrent backward kernels (``rf_lstm`` with ``retain_graph=False``) and
    thermally align ``rf_vgg`` (bs=256) kernels under the current ``MeasureConfig``."""
    targets = [
        ("rf_lstm", 32, FORWARD),
        ("rf_lstm", 32, BACKWARD),
        ("rf_lstm", 256, FORWARD),
        ("rf_lstm", 256, BACKWARD),
        ("rf_vgg", 256, FORWARD),
        ("rf_vgg", 256, BACKWARD),
    ]
    rows: list[dict] = []
    for model_name, bs, direction in targets:
        model = load_model(model_name, "cuda")
        x = model_input(model_name, bs, FRAME_LEN, "cuda")
        records = capture(model, x, level="module", direction=direction)
        total_mj = 0.0
        for rec in records:
            row = measure_kernel(rec, monitor, handle, cfg, gpu, input_source="captured", device="cuda")
            spec = KernelSpecification.from_signature(rec.signature)
            database.add_signature(Signature(spec, platform, row["time_s"], row["energy_j"]))
            total_mj += row["energy_j"] * 1e3
            rows.append({"model": model_name, "batch_size": bs, "direction": direction,
                         "kernel": rec.short_desc, "energy_j": row["energy_j"], "time_s": row["time_s"]})
        print(f"  [rfml] {model_name:10} bs={bs:<3} {direction:8}: {len(records):2d} kernels, sum={total_mj:8.2f} mJ")
        del model, x, records
        torch.cuda.empty_cache()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/signature_database.jsonl"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/home/ruofanw/workspace/e-calc/data/weights"))
    parser.add_argument("--report-out", type=Path, default=Path("data/lifecycle_kernel_validation.json"))
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--cooldown", type=float, default=3.0)
    parser.add_argument("--settle", type=float, default=3.0,
                        help="warmup settle seconds before each Zeus window (0 to disable)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-refresh-rfml", action="store_true",
                        help="skip refreshing rf_lstm backward and rf_vgg bs=256 kernels")
    args = parser.parse_args()

    set_precision()
    handle = nvml_handle_for_torch_device(0)
    gname = gpu_name(handle)
    pm = persistence_mode_on(handle)
    settle = args.settle if args.settle and args.settle > 0 else None
    print(f"GPU: {gname} | persistence_mode={pm} | settle={settle}s | duration={args.duration}s | database={args.database}")

    database = load(args.database)
    platform = Platform(gname, "default")
    monitor = make_monitor(0)
    cfg = MeasureConfig(
        measurement_duration_s=args.duration,
        cooldown_s=args.cooldown,
        num_warmup=50,
        num_calibration=200,
        warmup_settle_s=settle,
        repeats=args.repeats,
    )

    rfml_rows: list[dict] = []
    if not args.no_refresh_rfml:
        print("\n[0/3] Refreshing RFML kernels with warmup_settle and retain_graph=False recurrent backward...")
        rfml_rows = refresh_rfml_kernels(database, platform, monitor, handle, cfg, gname)

    print("\n[1/3] Measuring loss kernels (forward + backward) for all 10 objectives...")
    loss_rows = measure_all_losses(database, platform, monitor, handle, cfg, args.weights_dir)

    print("\n[2/3] Measuring AdamW optimizer step kernels...")
    opt_rows = measure_optimizers(database, platform, monitor, handle, cfg, args.weights_dir)

    dump(database, args.database)
    print(f"\nUpdated {args.database}: {len(database)} signatures, {len(database.pipelines())} pipelines")

    print("\n[3/3] Validating composed training steps vs end-to-end measurements...")
    val_rows = validate_e2e_training_steps(database, platform, monitor, handle, cfg)

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps({
        "gpu": gname,
        "persistence_mode": pm,
        "warmup_settle_s": settle,
        "measurement_duration_s": args.duration,
        "cooldown_s": args.cooldown,
        "refreshed_rfml_kernels": rfml_rows,
        "loss_kernels": loss_rows,
        "optimizer_kernels": opt_rows,
        "e2e_training_step_validation": val_rows,
    }, indent=2) + "\n")
    print(f"Wrote validation report to {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
