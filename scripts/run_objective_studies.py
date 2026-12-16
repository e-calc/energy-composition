#!/usr/bin/env python3
"""Run end-to-end tunable objective studies using real GPU training/evaluation and ecalc energy.

Produces ``ecalc.objective_study/1`` JSON files under ``--output-dir`` (default ``data/studies``)
covering:

- RFML Classification (``cross_entropy``, ``hinge``, ``top_k``) on ``rf_vgg``, ``rf_resnet``, ``rf_lstm``
- RFML Regression (``mse``, ``mae``) on ``rf_vgg``, ``rf_resnet``, ``rf_lstm``
- RFML Clustering (``differentiable_kmeans``, ``normalized_cut``) on ``rf_vgg``, ``rf_resnet``, ``rf_lstm``
- CV Object Detection (``yolo26_loss``, ``iou_loss``) on ``yolo26n/s/m/l/x`` over COCO val2017

Each candidate pairs real validation loss/metrics with lifecycle energy composed from an ``ecalc``
signature database. The resulting JSON studies can be queried with ``ecalc objectives rank`` and
``ecalc objectives frontier``.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from ecalc.calculus import Platform, load
from ecalc.objectives import (
    MODE_NORMALIZED,
    Candidate,
    ObjectiveStudy,
    dump_study,
    lifecycle_energy_from_database,
)
from ecalc.objectives.losses import (
    CrossEntropyObjective,
    DifferentiableKMeansObjective,
    HingeObjective,
    MAEObjective,
    MSEObjective,
    NormalizedCutObjective,
    TopKObjective,
    YOLO26LossObjective,
)
from ecalc.objectives.metrics import (
    classification_metrics,
    clustering_metrics,
    detection_metrics,
    regression_metrics,
)
from ecalc.rfml import FRAME_LEN, RFML

RF_MODULATIONS = ("bpsk", "qpsk", "8psk", "16qam", "64qam", "pam4", "2fsk", "4fsk")


# ---- synthetic physically-modeled 2 x 1024 IQ dataset -------------------------------------------

def _generate_iq_frame(rng: np.random.Generator, mod: str, snr_db: float, cfo: float, length: int = FRAME_LEN) -> np.ndarray:
    """Generate one normalized complex baseband IQ frame of shape ``(2, length)``."""
    sps = 8
    n_sym = length // sps
    t = np.arange(length, dtype=np.float64)

    if mod == "bpsk":
        syms = rng.choice([-1.0, 1.0], size=n_sym).astype(np.complex128)
        sig = np.repeat(syms, sps)
    elif mod == "qpsk":
        angles = rng.choice([0.25, 0.75, 1.25, 1.75], size=n_sym) * np.pi
        sig = np.repeat(np.exp(1j * angles), sps)
    elif mod == "8psk":
        angles = rng.integers(0, 8, size=n_sym) * (2.0 * np.pi / 8.0)
        sig = np.repeat(np.exp(1j * angles), sps)
    elif mod == "16qam":
        levels = np.array([-3.0, -1.0, 1.0, 3.0]) / math.sqrt(10.0)
        sig = np.repeat(rng.choice(levels, size=n_sym) + 1j * rng.choice(levels, size=n_sym), sps)
    elif mod == "64qam":
        levels = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0]) / math.sqrt(42.0)
        sig = np.repeat(rng.choice(levels, size=n_sym) + 1j * rng.choice(levels, size=n_sym), sps)
    elif mod == "pam4":
        levels = np.array([-3.0, -1.0, 1.0, 3.0]) / math.sqrt(5.0)
        sig = np.repeat(rng.choice(levels, size=n_sym).astype(np.complex128), sps)
    elif mod == "2fsk":
        freqs = np.repeat(rng.choice([-0.06, 0.06], size=n_sym), sps)
        phase = 2.0 * np.pi * np.cumsum(freqs)
        sig = np.exp(1j * phase)
    elif mod == "4fsk":
        freqs = np.repeat(rng.choice([-0.09, -0.03, 0.03, 0.09], size=n_sym), sps)
        phase = 2.0 * np.pi * np.cumsum(freqs)
        sig = np.exp(1j * phase)
    else:
        raise ValueError(f"unknown modulation {mod!r}")

    # Apply carrier frequency offset and random initial phase.
    phase0 = rng.uniform(0.0, 2.0 * np.pi)
    sig = sig * np.exp(1j * (2.0 * np.pi * cfo * t + phase0))

    # Add complex AWGN at the target SNR.
    sig_power = float(np.mean(np.abs(sig) ** 2))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = math.sqrt(noise_power / 2.0) * (rng.standard_normal(length) + 1j * rng.standard_normal(length))
    rx = sig + noise
    rx = rx / (np.sqrt(np.mean(np.abs(rx) ** 2)) + 1e-8)
    return np.stack([rx.real, rx.imag], axis=0).astype(np.float32)


def make_synthetic_rf_dataset(
    n_samples: int,
    *,
    seed: int,
    snr_range: tuple[float, float] = (0.0, 16.0),
    cfo_range: tuple[float, float] = (-0.05, 0.05),
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ``(iq_bcl, ap_blc, class_labels, reg_targets)``.

    - ``iq_bcl``: ``(N, 2, 1024)`` for ``rf_vgg`` / ``rf_resnet``
    - ``ap_blc``: ``(N, 1024, 2)`` normalized amplitude/phase for ``rf_lstm``
    - ``class_labels``: ``(N,)`` integer modulation class in ``[0, 8)``
    - ``reg_targets``: ``(N, 2)`` normalized ``[snr_norm, cfo_norm]`` in ``[-1, 1]``
    """
    rng = np.random.default_rng(seed)
    iq = np.empty((n_samples, 2, FRAME_LEN), dtype=np.float32)
    labels = np.empty((n_samples,), dtype=np.int64)
    reg = np.empty((n_samples, 2), dtype=np.float32)

    snr_lo, snr_hi = snr_range
    cfo_lo, cfo_hi = cfo_range
    for i in range(n_samples):
        cls = i % len(RF_MODULATIONS)
        snr = float(rng.uniform(snr_lo, snr_hi))
        cfo = float(rng.uniform(cfo_lo, cfo_hi))
        iq[i] = _generate_iq_frame(rng, RF_MODULATIONS[cls], snr, cfo)
        labels[i] = cls
        reg[i, 0] = 2.0 * (snr - snr_lo) / (snr_hi - snr_lo) - 1.0
        reg[i, 1] = 2.0 * (cfo - cfo_lo) / (cfo_hi - cfo_lo) - 1.0

    perm = rng.permutation(n_samples)
    iq = iq[perm]
    labels = labels[perm]
    reg = reg[perm]

    # Amplitude / phase representation (B, L, 2) for rf_lstm.
    amp = np.sqrt(iq[:, 0, :] ** 2 + iq[:, 1, :] ** 2)
    phase = np.arctan2(iq[:, 1, :], iq[:, 0, :]) / np.pi
    ap = np.stack([amp, phase], axis=-1).astype(np.float32)
    return torch.from_numpy(iq), torch.from_numpy(ap), torch.from_numpy(labels), torch.from_numpy(reg)


# ---- RFML trainable adapters (preserve exact ecalc RFML backbone) -------------------------------

class RFMLTrainableHead(nn.Module):
    """Wraps an ``ecalc.rfml`` backbone so logits, regression outputs, or embeddings are exposed."""

    def __init__(self, model_name: str, task: str, out_dim: int, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        base = RFML[model_name]()
        self.model_name = model_name
        self.task = task
        self.backbone = nn.ModuleList(list(base.layers[:-1]))
        self.is_lstm = model_name == "rf_lstm"
        self.head = nn.Linear(128, out_dim)

    def encode(self, x: Tensor) -> Tensor:
        for layer in self.backbone:
            x = layer(x)
        return x[:, -1] if self.is_lstm else x

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.encode(x))


def _train_rfml_classification(
    model_name: str,
    objective_name: str,
    loss_fn: nn.Module,
    x_train: Tensor,
    y_train: Tensor,
    x_val: Tensor,
    y_val: Tensor,
    *,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> tuple[float, dict[str, float], int, RFMLTrainableHead]:
    model = RFMLTrainableHead(model_name, "classification", out_dim=len(RF_MODULATIONS), seed=0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False)
    steps = 0
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            steps += 1

    model.eval()
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=256, shuffle=False)
    all_logits: list[Tensor] = []
    all_targets: list[Tensor] = []
    losses: list[float] = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            losses.append(float(loss_fn(logits, yb).item()) * xb.shape[0])
            all_logits.append(logits.cpu())
            all_targets.append(yb.cpu())
    val_loss = sum(losses) / len(x_val)
    metrics = classification_metrics(torch.cat(all_logits), torch.cat(all_targets), top_k=3)
    return val_loss, metrics, steps, model


def _train_rfml_regression(
    model_name: str,
    loss_fn: nn.Module,
    x_train: Tensor,
    y_train: Tensor,
    x_val: Tensor,
    y_val: Tensor,
    *,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> tuple[float, dict[str, float], int]:
    model = RFMLTrainableHead(model_name, "regression", out_dim=2, seed=0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False)
    steps = 0
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            steps += 1

    model.eval()
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=256, shuffle=False)
    all_preds: list[Tensor] = []
    all_targets: list[Tensor] = []
    losses: list[float] = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            losses.append(float(loss_fn(preds, yb).item()) * xb.shape[0])
            all_preds.append(preds.cpu())
            all_targets.append(yb.cpu())
    val_loss = sum(losses) / len(x_val)
    metrics = regression_metrics(torch.cat(all_preds), torch.cat(all_targets))
    return val_loss, metrics, steps


def _extract_embeddings(encoder: RFMLTrainableHead, x: Tensor, device: torch.device) -> Tensor:
    encoder.eval()
    loader = DataLoader(TensorDataset(x), batch_size=256, shuffle=False)
    chunks: list[Tensor] = []
    with torch.no_grad():
        for (xb,) in loader:
            chunks.append(encoder.encode(xb.to(device)).cpu())
    return torch.cat(chunks, dim=0)


def _train_rfml_clustering(
    encoder: RFMLTrainableHead,
    objective_name: str,
    x_train: Tensor,
    y_train: Tensor,
    x_val: Tensor,
    y_val: Tensor,
    *,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> tuple[float, dict[str, float], int]:
    """Optimize clustering objective (Differentiable k-Means or Normalized Cut) on RFML embeddings."""
    num_clusters = len(RF_MODULATIONS)
    z_train = _extract_embeddings(encoder, x_train, device)
    z_val = _extract_embeddings(encoder, x_val, device)
    embed_dim = int(z_train.shape[1])

    torch.manual_seed(0)
    if objective_name == "differentiable_kmeans":
        loss_fn: nn.Module = DifferentiableKMeansObjective(
            num_clusters=num_clusters, embedding_dim=embed_dim, temperature=0.1, normalize_embeddings=True
        ).to(device)
        # Initialize centroids from spread-out training embeddings (k-means++-style seeding).
        with torch.no_grad():
            z_norm = torch.nn.functional.normalize(z_train, dim=-1)
            chosen = [0]
            for _ in range(1, num_clusters):
                c_so_far = z_norm[chosen]
                d2 = (1.0 - z_norm @ c_so_far.T).clamp(min=0.0).min(dim=1).values
                chosen.append(int(d2.argmax().item()))
            assert isinstance(loss_fn, DifferentiableKMeansObjective) and loss_fn.centroids is not None
            loss_fn.centroids.copy_(z_norm[chosen].to(device))
        assign_head: nn.Module | None = None
        params = list(loss_fn.parameters())
    else:
        loss_fn = NormalizedCutObjective(affinity="cosine", from_logits=True, balance_weight=1.0).to(device)
        assign_head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, num_clusters)).to(device)
        params = list(assign_head.parameters())

    optimizer = torch.optim.AdamW(params, lr=lr * 5.0, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(z_train), batch_size=batch_size, shuffle=True, drop_last=False)
    steps = 0
    if assign_head is not None:
        assign_head.train()
    for _ in range(epochs):
        for (zb,) in loader:
            zb = zb.to(device)
            optimizer.zero_grad(set_to_none=True)
            if objective_name == "differentiable_kmeans":
                loss = loss_fn(zb)
            else:
                assert assign_head is not None
                loss = loss_fn(zb, assign_head(zb))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            steps += 1

    if assign_head is not None:
        assign_head.eval()
    with torch.no_grad():
        zv = z_val.to(device)
        if objective_name == "differentiable_kmeans":
            assert isinstance(loss_fn, DifferentiableKMeansObjective)
            val_loss = float(loss_fn(zv).item())
            probs, _ = loss_fn.soft_assignments(zv)
            pred_c = probs.argmax(dim=-1).cpu()
        else:
            assert assign_head is not None
            scores = assign_head(zv)
            val_loss = float(loss_fn(zv, scores).item())
            pred_c = scores.argmax(dim=-1).cpu()
    metrics = clustering_metrics(y_val, pred_c)
    return val_loss, metrics, steps


def run_rfml_studies(
    database,
    platform: Platform,
    device: torch.device,
    *,
    train_samples: int,
    val_samples: int,
    epochs: int,
    output_dir: Path,
) -> list[ObjectiveStudy]:
    print(f"\n[RFML] Generating synthetic 2x1024 IQ dataset ({train_samples} train / {val_samples} val)...")
    iq_tr, ap_tr, cls_tr, reg_tr = make_synthetic_rf_dataset(train_samples, seed=42)
    iq_va, ap_va, cls_va, reg_va = make_synthetic_rf_dataset(val_samples, seed=1337)

    rfml_models = ("rf_vgg", "rf_resnet", "rf_lstm")
    batch_sizes = (32, 256)
    lrs = {"rf_vgg": 1e-3, "rf_resnet": 1e-3, "rf_lstm": 2e-3}
    studies: list[ObjectiveStudy] = []

    def inputs_for(model_name: str) -> tuple[Tensor, Tensor]:
        return (ap_tr, ap_va) if model_name == "rf_lstm" else (iq_tr, iq_va)

    # 1. Classification: cross_entropy, hinge, top_k
    trained_encoders: dict[tuple[str, int], tuple[RFMLTrainableHead, int]] = {}
    cls_specs: list[tuple[str, Callable[[], nn.Module]]] = [
        ("cross_entropy", lambda: CrossEntropyObjective()),
        ("hinge", lambda: HingeObjective(variant="multiclass")),
        ("top_k", lambda: TopKObjective(k=3, tau=1.0)),
    ]
    for obj_name, loss_factory in cls_specs:
        candidates: list[Candidate] = []
        for model_name in rfml_models:
            x_tr, x_va = inputs_for(model_name)
            for bs in batch_sizes:
                t0 = time.perf_counter()
                val_loss, metrics, steps, trained_model = _train_rfml_classification(
                    model_name,
                    obj_name,
                    loss_factory(),
                    x_tr,
                    cls_tr,
                    x_va,
                    cls_va,
                    batch_size=bs,
                    epochs=epochs,
                    lr=lrs[model_name],
                    device=device,
                )
                if obj_name == "cross_entropy":
                    trained_encoders[(model_name, bs)] = (trained_model, steps)
                energy = lifecycle_energy_from_database(
                    database,
                    model_name,
                    platform,
                    train_batch_size=bs,
                    inference_batch_size=bs,
                    train_steps=steps,
                    input_size=FRAME_LEN,
                    objective=obj_name,
                    optimizer="adamw",
                )
                cand = Candidate(
                    name=f"{model_name}/bs={bs}",
                    model=model_name,
                    objective=obj_name,
                    loss_value=val_loss,
                    energy=energy,
                    metrics=metrics,
                    config={"batch_size": bs, "epochs": epochs, "train_steps": steps, "lr": lrs[model_name]},
                )
                candidates.append(cand)
                dt = time.perf_counter() - t0
                print(
                    f"  [RFML/{obj_name}] {cand.name:18} loss={val_loss:.4f} acc={metrics['accuracy']:.3f} "
                    f"top3={metrics['top_k']:.3f} E_train={energy.train_energy_joules:.2f}J "
                    f"E_inf={energy.inference_energy_per_query_joules * 1e3:.3f}mJ/q ({dt:.1f}s)"
                )
        study = ObjectiveStudy(
            name=f"rfml_classification_{obj_name}",
            domain="rfml",
            task="classification",
            objective=obj_name,
            platform=platform,
            candidates=tuple(candidates),
            metadata={"dataset": "synthetic_iq_8mod", "train_samples": train_samples, "val_samples": val_samples,
                      "epochs": epochs},
        )
        dump_study(study, output_dir / f"{study.name}.json")
        studies.append(study)

    # 2. Regression: mse, mae
    reg_specs: list[tuple[str, Callable[[], nn.Module]]] = [
        ("mse", lambda: MSEObjective()),
        ("mae", lambda: MAEObjective()),
    ]
    for obj_name, loss_factory in reg_specs:
        candidates = []
        for model_name in rfml_models:
            x_tr, x_va = inputs_for(model_name)
            for bs in batch_sizes:
                t0 = time.perf_counter()
                val_loss, metrics, steps = _train_rfml_regression(
                    model_name,
                    loss_factory(),
                    x_tr,
                    reg_tr,
                    x_va,
                    reg_va,
                    batch_size=bs,
                    epochs=epochs,
                    lr=lrs[model_name],
                    device=device,
                )
                energy = lifecycle_energy_from_database(
                    database,
                    model_name,
                    platform,
                    train_batch_size=bs,
                    inference_batch_size=bs,
                    train_steps=steps,
                    input_size=FRAME_LEN,
                    objective=obj_name,
                    optimizer="adamw",
                )
                cand = Candidate(
                    name=f"{model_name}/bs={bs}",
                    model=model_name,
                    objective=obj_name,
                    loss_value=val_loss,
                    energy=energy,
                    metrics=metrics,
                    config={"batch_size": bs, "epochs": epochs, "train_steps": steps, "lr": lrs[model_name]},
                )
                candidates.append(cand)
                dt = time.perf_counter() - t0
                print(
                    f"  [RFML/{obj_name}] {cand.name:18} loss={val_loss:.4f} mse={metrics['mse']:.4f} "
                    f"mae={metrics['mae']:.4f} E_train={energy.train_energy_joules:.2f}J "
                    f"E_inf={energy.inference_energy_per_query_joules * 1e3:.3f}mJ/q ({dt:.1f}s)"
                )
        study = ObjectiveStudy(
            name=f"rfml_regression_{obj_name}",
            domain="rfml",
            task="regression",
            objective=obj_name,
            platform=platform,
            candidates=tuple(candidates),
            metadata={"dataset": "synthetic_iq_snr_cfo", "train_samples": train_samples, "val_samples": val_samples,
                      "epochs": epochs},
        )
        dump_study(study, output_dir / f"{study.name}.json")
        studies.append(study)

    # 3. Clustering: differentiable_kmeans, normalized_cut
    for obj_name in ("differentiable_kmeans", "normalized_cut"):
        candidates = []
        for model_name in rfml_models:
            x_tr, x_va = inputs_for(model_name)
            for bs in batch_sizes:
                t0 = time.perf_counter()
                encoder, enc_steps = trained_encoders[(model_name, bs)]
                val_loss, metrics, cluster_steps = _train_rfml_clustering(
                    encoder,
                    obj_name,
                    x_tr,
                    cls_tr,
                    x_va,
                    cls_va,
                    batch_size=bs,
                    epochs=epochs,
                    lr=lrs[model_name],
                    device=device,
                )
                energy = lifecycle_energy_from_database(
                    database,
                    model_name,
                    platform,
                    train_batch_size=bs,
                    inference_batch_size=bs,
                    train_steps=enc_steps,
                    input_size=FRAME_LEN,
                    objective=obj_name,
                    optimizer="adamw",
                )
                cand = Candidate(
                    name=f"{model_name}/bs={bs}",
                    model=model_name,
                    objective=obj_name,
                    loss_value=val_loss,
                    energy=energy,
                    metrics=metrics,
                    config={"batch_size": bs, "epochs": epochs, "encoder_train_steps": enc_steps,
                            "cluster_steps": cluster_steps, "lr": lrs[model_name]},
                )
                candidates.append(cand)
                dt = time.perf_counter() - t0
                print(
                    f"  [RFML/{obj_name}] {cand.name:18} loss={val_loss:.4f} v={metrics['v_measure']:.3f} "
                    f"purity={metrics['purity']:.3f} ri={metrics['rand_index']:.3f} "
                    f"E_train={energy.train_energy_joules:.2f}J "
                    f"E_inf={energy.inference_energy_per_query_joules * 1e3:.3f}mJ/q ({dt:.1f}s)"
                )
        study = ObjectiveStudy(
            name=f"rfml_clustering_{obj_name}",
            domain="rfml",
            task="clustering",
            objective=obj_name,
            platform=platform,
            candidates=tuple(candidates),
            metadata={"dataset": "synthetic_iq_8mod", "train_samples": train_samples, "val_samples": val_samples,
                      "epochs": epochs},
        )
        dump_study(study, output_dir / f"{study.name}.json")
        studies.append(study)

    return studies


# ---- CV Object Detection: YOLO26 n/s/m/l/x on COCO val2017 --------------------------------------

def _load_coco_subset(coco_dir: Path, n_images: int, imgsz: int = 640) -> list[tuple[Tensor, Tensor, Tensor]]:
    """Load ``n_images`` labeled COCO val2017 samples as ``(img_chw_float, cls_1d, bboxes_cxcywh)``."""
    from PIL import Image

    img_dir = coco_dir / "images" / "val2017"
    lbl_dir = coco_dir / "labels" / "val2017"
    samples: list[tuple[Tensor, Tensor, Tensor]] = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        lines = [ln.strip().split() for ln in lbl_path.read_text().splitlines() if ln.strip()]
        if not lines:
            continue
        arr = np.array(Image.open(img_path).convert("RGB").resize((imgsz, imgsz)), dtype=np.float32) / 255.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1)
        cls_list = [int(float(parts[0])) for parts in lines]
        box_list = [[float(v) for v in parts[1:5]] for parts in lines]
        samples.append((img_t, torch.tensor(cls_list, dtype=torch.long), torch.tensor(box_list, dtype=torch.float32)))
        if len(samples) >= n_images:
            break
    if not samples:
        raise RuntimeError(f"no labeled COCO val2017 images found under {coco_dir}")
    return samples


def _evaluate_yolo26_on_coco(
    weights_path: Path,
    samples: list[tuple[Tensor, Tensor, Tensor]],
    *,
    batch_size: int,
    imgsz: int,
    device: torch.device,
) -> tuple[float, float, dict[str, float]]:
    """Return ``(yolo26_loss, iou_box_loss, detection_metrics)`` on ``samples``."""
    from ultralytics.nn.tasks import load_checkpoint

    model, _ = load_checkpoint(str(weights_path), device=device, fuse=False)
    criterion = YOLO26LossObjective(model)
    box_gain = float(getattr(model.args, "box", 1.0)) or 1.0

    total_loss_sum = 0.0
    box_loss_sum = 0.0
    n_batches = 0
    predictions: list[dict[str, Tensor]] = []
    ground_truths: list[dict[str, Tensor]] = []

    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        imgs = torch.stack([s[0] for s in chunk]).to(device)
        batch_idx_list = []
        cls_list = []
        box_list = []
        for b_i, (_, cls_t, box_t) in enumerate(chunk):
            batch_idx_list.append(torch.full((cls_t.shape[0],), float(b_i), dtype=torch.float32))
            cls_list.append(cls_t.float().unsqueeze(1))
            box_list.append(box_t)
            # Ground-truth in pixel xyxy for detection_metrics.
            cx, cy, w, h = box_t.unbind(-1)
            gt_xyxy = torch.stack((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), dim=-1) * float(imgsz)
            ground_truths.append({"boxes": gt_xyxy, "labels": cls_t})

        batch = {
            "batch_idx": torch.cat(batch_idx_list).to(device),
            "cls": torch.cat(cls_list).to(device),
            "bboxes": torch.cat(box_list).to(device),
        }

        # 1. Exact YOLO26 training-mode loss (no weight update).
        model.train()
        with torch.no_grad():
            raw_preds = model(imgs)
            loss_val, comps = criterion(raw_preds, batch, return_components=True)
            total_loss_sum += float(loss_val.item())
            raw_box = float(comps.get("box_loss", loss_val).item())
            box_loss_sum += raw_box / box_gain
            n_batches += 1

        # 2. NMS-free end-to-end detections for mAP / AP@0.5 / IoU.
        model.end2end = True
        model.eval()
        with torch.no_grad():
            det_out = model(imgs)[0].cpu()  # (B, 300, 6): x1, y1, x2, y2, score, cls
        for b_i in range(det_out.shape[0]):
            dets = det_out[b_i]
            keep = dets[:, 4] >= 0.05
            dets = dets[keep]
            predictions.append({
                "boxes": dets[:, :4],
                "scores": dets[:, 4],
                "labels": dets[:, 5].long(),
            })

    metrics = detection_metrics(predictions, ground_truths)
    return total_loss_sum / max(1, n_batches), box_loss_sum / max(1, n_batches), metrics


def run_yolo26_studies(
    database,
    platform: Platform,
    device: torch.device,
    *,
    coco_dir: Path,
    weights_dir: Path,
    n_images: int,
    train_images_budget: int,
    output_dir: Path,
) -> list[ObjectiveStudy]:
    print(f"\n[CV/YOLO26] Loading {n_images} labeled COCO val2017 images from {coco_dir}...")
    samples = _load_coco_subset(coco_dir, n_images=n_images, imgsz=640)
    models = ("yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x")
    batch_sizes = (1, 8)

    # Evaluate each model's real COCO validation loss & mAP once (independent of batch size),
    # then compose lifecycle energy across batch sizes (1 and 8) using the ecalc A40 database.
    yolo_candidates: list[Candidate] = []
    iou_candidates: list[Candidate] = []

    for model_name in models:
        weights_path = weights_dir / f"{model_name}.pt"
        t0 = time.perf_counter()
        yolo_loss, box_loss, metrics = _evaluate_yolo26_on_coco(
            weights_path, samples, batch_size=8, imgsz=640, device=device
        )
        dt = time.perf_counter() - t0
        print(
            f"  [CV/COCO] {model_name:8} yolo_loss={yolo_loss:.3f} iou_box_loss={box_loss:.3f} "
            f"mAP={metrics['map']:.3f} AP50={metrics['ap']:.3f} IoU={metrics['iou']:.3f} ({dt:.1f}s)"
        )
        for bs in batch_sizes:
            # Fixed training sample budget (e.g., 1 epoch of fine-tuning = train_images_budget images).
            train_steps = max(1, train_images_budget // bs)
            yolo_energy = lifecycle_energy_from_database(
                database,
                model_name,
                platform,
                train_batch_size=bs,
                inference_batch_size=bs,
                train_steps=train_steps,
                input_size=640,
                objective="yolo26_loss",
                optimizer="adamw",
            )
            iou_energy = lifecycle_energy_from_database(
                database,
                model_name,
                platform,
                train_batch_size=bs,
                inference_batch_size=bs,
                train_steps=train_steps,
                input_size=640,
                objective="iou_loss",
                optimizer="adamw",
            )
            cfg = {"batch_size": bs, "imgsz": 640, "train_images_budget": train_images_budget, "train_steps": train_steps,
                   "optimizer": "adamw"}
            yolo_candidates.append(Candidate(
                name=f"{model_name}/bs={bs}",
                model=model_name,
                objective="yolo26_loss",
                loss_value=yolo_loss,
                energy=yolo_energy,
                metrics=metrics,
                config=cfg,
            ))
            iou_candidates.append(Candidate(
                name=f"{model_name}/bs={bs}",
                model=model_name,
                objective="iou_loss",
                loss_value=box_loss,
                energy=iou_energy,
                metrics=metrics,
                config=cfg,
            ))

    yolo_study = ObjectiveStudy(
        name="cv_detection_yolo26_loss",
        domain="cv",
        task="object_detection",
        objective="yolo26_loss",
        platform=platform,
        candidates=tuple(yolo_candidates),
        metadata={"dataset": "coco_val2017", "eval_images": len(samples), "train_images_budget": train_images_budget},
    )
    iou_study = ObjectiveStudy(
        name="cv_detection_iou_loss",
        domain="cv",
        task="object_detection",
        objective="iou_loss",
        platform=platform,
        candidates=tuple(iou_candidates),
        metadata={"dataset": "coco_val2017", "eval_images": len(samples), "train_images_budget": train_images_budget},
    )
    dump_study(yolo_study, output_dir / f"{yolo_study.name}.json")
    dump_study(iou_study, output_dir / f"{iou_study.name}.json")
    return [yolo_study, iou_study]


def print_tradeoff_summary(studies: list[ObjectiveStudy]) -> None:
    print("\n================ Lifecycle B'(x; lambda, N) Summary ================")
    for study in studies:
        print(f"\n{study.name} ({study.domain}/{study.task}/{study.objective}, {len(study.candidates)} configs):")
        for scale in (1_000, 100_000, 10_000_000):
            front = study.pareto(scale)
            best_acc = study.rank(0.0, scale, mode=MODE_NORMALIZED)[0]
            best_bal = study.rank(0.5, scale, mode=MODE_NORMALIZED)[0]
            best_eng = study.rank(1.0, scale, mode=MODE_NORMALIZED)[0]
            print(
                f"  N={scale:>10,}: frontier={len(front)}/{len(study.candidates)} "
                f"| lam=0: {best_acc.candidate.name} (B={best_acc.loss_value:.4f}, E={best_acc.total_energy_joules:.1f}J) "
                f"| lam=0.5: {best_bal.candidate.name} "
                f"| lam=1: {best_eng.candidate.name} (E={best_eng.total_energy_joules:.1f}J)"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/signature_database.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/studies"))
    parser.add_argument("--coco-dir", type=Path, default=Path("/home/ruofanw/workspace/datasets/coco"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/home/ruofanw/workspace/e-calc/data/weights"))
    parser.add_argument("--rfml-train-samples", type=int, default=2048)
    parser.add_argument("--rfml-val-samples", type=int, default=512)
    parser.add_argument("--rfml-epochs", type=int, default=12)
    parser.add_argument("--coco-eval-images", type=int, default=128)
    parser.add_argument("--yolo-train-images", type=int, default=4096)
    parser.add_argument("--skip-rfml", action="store_true")
    parser.add_argument("--skip-yolo", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Database: {args.database}")
    database = load(args.database)
    platform = database.platforms()[0]

    studies: list[ObjectiveStudy] = []
    if not args.skip_rfml:
        studies.extend(run_rfml_studies(
            database,
            platform,
            device,
            train_samples=args.rfml_train_samples,
            val_samples=args.rfml_val_samples,
            epochs=args.rfml_epochs,
            output_dir=args.output_dir,
        ))
    if not args.skip_yolo:
        studies.extend(run_yolo26_studies(
            database,
            platform,
            device,
            coco_dir=args.coco_dir,
            weights_dir=args.weights_dir,
            n_images=args.coco_eval_images,
            train_images_budget=args.yolo_train_images,
            output_dir=args.output_dir,
        ))
    print_tradeoff_summary(studies)
    print(f"\nWrote {len(studies)} study JSON files to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
