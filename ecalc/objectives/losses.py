"""PyTorch ``nn.Module`` implementations of all cataloged task objective functions.

Optional module requiring ``torch`` (installed via ``ecalc[capture]``). Every loss is an
``nn.Module`` so it can be used both inside training/evaluation loops and captured/measured as a
kernel by ``ecalc``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _squared_euclidean(a: Tensor, b: Tensor) -> Tensor:
    """Differentiable squared L2 distance matrix without ``sqrt`` (avoids NaN grad at zero)."""
    a2 = a.pow(2).sum(dim=-1, keepdim=True)
    b2 = b.pow(2).sum(dim=-1).unsqueeze(0)
    return (a2 + b2 - 2.0 * (a @ b.T)).clamp(min=0.0)


# ---- box utilities (shared by IoU and DETR losses) ----------------------------------------------

def cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    half_w = 0.5 * w.clamp(min=0.0)
    half_h = 0.5 * h.clamp(min=0.0)
    return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), dim=-1)


def pairwise_box_iou(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-7) -> tuple[Tensor, Tensor]:
    """Pairwise IoU and union area between ``boxes1`` (N, 4) and ``boxes2`` (M, 4) in ``xyxy``."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + eps), union


def pairwise_generalized_box_iou(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-7) -> Tensor:
    """Pairwise Generalized IoU (GIoU) between ``boxes1`` (N, 4) and ``boxes2`` (M, 4) in ``xyxy``."""
    iou, union = pairwise_box_iou(boxes1, boxes2, eps=eps)
    lt = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    enclosing = wh[:, :, 0] * wh[:, :, 1]
    return iou - (enclosing - union) / (enclosing + eps)


def elementwise_box_iou_loss(
    pred_boxes: Tensor,
    target_boxes: Tensor,
    *,
    box_format: str = "xyxy",
    variant: str = "ciou",
    eps: float = 1e-7,
) -> Tensor:
    """Per-box IoU / GIoU / CIoU loss for aligned box tensors ``(..., 4)``."""
    if box_format == "cxcywh":
        b1 = cxcywh_to_xyxy(pred_boxes)
        b2 = cxcywh_to_xyxy(target_boxes)
    elif box_format == "xyxy":
        b1, b2 = pred_boxes, target_boxes
    else:
        raise ValueError(f"box_format must be 'xyxy' or 'cxcywh', got {box_format!r}")

    w1 = (b1[..., 2] - b1[..., 0]).clamp(min=eps)
    h1 = (b1[..., 3] - b1[..., 1]).clamp(min=eps)
    w2 = (b2[..., 2] - b2[..., 0]).clamp(min=eps)
    h2 = (b2[..., 3] - b2[..., 1]).clamp(min=eps)

    inter_x1 = torch.maximum(b1[..., 0], b2[..., 0])
    inter_y1 = torch.maximum(b1[..., 1], b2[..., 1])
    inter_x2 = torch.minimum(b1[..., 2], b2[..., 2])
    inter_y2 = torch.minimum(b1[..., 3], b2[..., 3])
    inter = (inter_x2 - inter_x1).clamp(min=0.0) * (inter_y2 - inter_y1).clamp(min=0.0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    if variant == "iou":
        return 1.0 - iou

    enc_x1 = torch.minimum(b1[..., 0], b2[..., 0])
    enc_y1 = torch.minimum(b1[..., 1], b2[..., 1])
    enc_x2 = torch.maximum(b1[..., 2], b2[..., 2])
    enc_y2 = torch.maximum(b1[..., 3], b2[..., 3])
    enc_w = (enc_x2 - enc_x1).clamp(min=eps)
    enc_h = (enc_y2 - enc_y1).clamp(min=eps)

    if variant == "giou":
        enclosing = enc_w * enc_h + eps
        giou = iou - (enclosing - union) / enclosing
        return 1.0 - giou

    if variant == "ciou":
        c2 = enc_w.pow(2) + enc_h.pow(2) + eps
        cx1 = 0.5 * (b1[..., 0] + b1[..., 2])
        cy1 = 0.5 * (b1[..., 1] + b1[..., 3])
        cx2 = 0.5 * (b2[..., 0] + b2[..., 2])
        cy2 = 0.5 * (b2[..., 1] + b2[..., 3])
        rho2 = (cx1 - cx2).pow(2) + (cy1 - cy2).pow(2)
        v = (4.0 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
        with torch.no_grad():
            alpha = v / (1.0 - iou + v + eps)
        ciou = iou - (rho2 / c2 + alpha * v)
        return 1.0 - ciou

    raise ValueError(f"variant must be 'iou', 'giou', or 'ciou', got {variant!r}")


# ---- classification losses ----------------------------------------------------------------------

class CrossEntropyObjective(nn.Module):
    """Standard cross-entropy classification loss."""

    def __init__(self, *, label_smoothing: float = 0.0, reduction: str = "mean") -> None:
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.cross_entropy(logits, targets.long(), label_smoothing=self.label_smoothing, reduction=self.reduction)


class HingeObjective(nn.Module):
    """Hinge classification loss.

    - ``variant="multiclass"`` (default): multi-class margin hinge loss (``F.multi_margin_loss``)
      taking ``(N, C)`` scores and ``(N,)`` integer class targets.
    - ``variant="embedding"``: pairwise/binary ``F.hinge_embedding_loss`` taking inputs and
      ``{-1, +1}`` targets.
    """

    def __init__(
        self,
        *,
        variant: str = "multiclass",
        margin: float = 1.0,
        p: int = 1,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if variant not in ("multiclass", "embedding"):
            raise ValueError(f"variant must be 'multiclass' or 'embedding', got {variant!r}")
        self.variant = variant
        self.margin = float(margin)
        self.p = int(p)
        self.reduction = reduction

    def forward(self, inputs: Tensor, targets: Tensor) -> Tensor:
        if self.variant == "multiclass":
            return F.multi_margin_loss(inputs, targets.long(), p=self.p, margin=self.margin, reduction=self.reduction)
        return F.hinge_embedding_loss(inputs, targets, margin=self.margin, reduction=self.reduction)


class TopKObjective(nn.Module):
    """Differentiable smooth Top-K classification loss.

    Computes a smooth surrogate of the top-k margin loss by comparing the target class logit
    against the smooth top-k competing classes via temperature-scaled log-sum-exp over margins
    (following smooth top-k SVM formulations). Reduces to a smooth multiclass margin loss when
    ``k == 1``.
    """

    def __init__(self, *, k: int = 5, tau: float = 1.0, margin: float = 1.0, reduction: str = "mean") -> None:
        super().__init__()
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k!r}")
        if tau <= 0:
            raise ValueError(f"tau must be > 0, got {tau!r}")
        self.k = int(k)
        self.tau = float(tau)
        self.margin = float(margin)
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        targets = targets.long()
        n, num_classes = logits.shape
        k_eff = min(self.k, max(1, num_classes - 1))
        target_scores = logits.gather(1, targets.unsqueeze(1))  # (N, 1)

        # Build competing-class mask so only non-target classes contribute margin violations.
        mask = torch.ones((n, num_classes), dtype=torch.bool, device=logits.device)
        mask.scatter_(1, targets.unsqueeze(1), False)
        other_logits = logits.masked_select(mask).view(n, num_classes - 1)

        # Top-k competing margins relative to target class, aggregated smoothly.
        topk_other, _ = torch.topk(other_logits, k=k_eff, dim=1)
        # Positive whenever the k-th strongest competing class beats target_score - margin.
        margins = topk_other - target_scores + self.margin  # (N, k_eff)
        # Smooth approximation to max(0, mean_j margins_j) via softplus over logsumexp-weighted top-k.
        # For top-k error, we penalize only when at least k competitors exceed target_score:
        # the k-th largest competitor is min(topk_other), approximated smoothly via -tau*logsumexp(-m/tau).
        smooth_kth_margin = -self.tau * torch.logsumexp(-margins / self.tau, dim=1)
        per_sample = F.softplus(smooth_kth_margin, beta=1.0 / self.tau)

        if self.reduction == "mean":
            return per_sample.mean()
        if self.reduction == "sum":
            return per_sample.sum()
        if self.reduction == "none":
            return per_sample
        raise ValueError(f"unknown reduction {self.reduction!r}")


# ---- regression losses --------------------------------------------------------------------------

class MSEObjective(nn.Module):
    """Mean squared error regression loss."""

    def __init__(self, *, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        return F.mse_loss(predictions, targets, reduction=self.reduction)


class MAEObjective(nn.Module):
    """Mean absolute error (L1) regression loss."""

    def __init__(self, *, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        return F.l1_loss(predictions, targets, reduction=self.reduction)


# ---- clustering losses --------------------------------------------------------------------------

class DifferentiableKMeansObjective(nn.Module):
    """Differentiable k-Means (soft sum-of-squared-distances / SSD) clustering objective.

    Given embeddings ``z`` of shape ``(N, D)`` and centroids ``c`` of shape ``(K, D)`` (either
    passed directly or held as a learnable parameter when ``embedding_dim`` is provided), computes

        q_ik = softmax_k(-||z_i - c_k||^2 / temperature)
        L_SSD = mean_i sum_k q_ik * ||z_i - c_k||^2
    """

    def __init__(
        self,
        *,
        num_clusters: int = 8,
        embedding_dim: int | None = None,
        temperature: float = 0.5,
        normalize_embeddings: bool = True,
    ) -> None:
        super().__init__()
        if num_clusters < 2:
            raise ValueError(f"num_clusters must be >= 2, got {num_clusters!r}")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature!r}")
        self.num_clusters = int(num_clusters)
        self.temperature = float(temperature)
        self.normalize_embeddings = bool(normalize_embeddings)
        if embedding_dim is not None:
            self.centroids: nn.Parameter | None = nn.Parameter(
                torch.randn(self.num_clusters, int(embedding_dim)) * 0.1
            )
        else:
            self.centroids = None

    def _resolve_centroids(self, embeddings: Tensor, centroids: Tensor | None) -> Tensor:
        if centroids is not None:
            return centroids
        if self.centroids is not None:
            return self.centroids
        # Deterministic subset initialization when neither external nor learnable centroids are set.
        n = embeddings.shape[0]
        k = min(self.num_clusters, n)
        indices = torch.linspace(0, n - 1, steps=k, device=embeddings.device).long()
        return embeddings.detach().index_select(0, indices)

    def soft_assignments(self, embeddings: Tensor, centroids: Tensor | None = None) -> tuple[Tensor, Tensor]:
        z = F.normalize(embeddings, dim=-1) if self.normalize_embeddings else embeddings
        c = self._resolve_centroids(z, centroids)
        if self.normalize_embeddings:
            c = F.normalize(c, dim=-1)
        sq_dists = _squared_euclidean(z, c)  # (N, K)
        probs = F.softmax(-sq_dists / self.temperature, dim=-1)
        return probs, sq_dists

    def forward(self, embeddings: Tensor, centroids: Tensor | None = None) -> Tensor:
        probs, sq_dists = self.soft_assignments(embeddings, centroids)
        return (probs * sq_dists).sum(dim=-1).mean()


class NormalizedCutObjective(nn.Module):
    """Differentiable graph Normalized Cut (NCut) clustering objective.

    Builds a symmetric pairwise affinity matrix ``W`` from embeddings ``z`` ``(N, D)`` and computes
    the continuous relaxation of the K-way normalized cut over soft cluster assignments ``P``
    ``(N, K)`` (passed as logits when ``from_logits=True``):

        NCut(P) = sum_k (1 - (P^T W P)_kk / (d^T P_k + eps))

    Optional ``balance_weight`` adds a cluster-balance regularizer encouraging non-empty partitions.
    """

    def __init__(
        self,
        *,
        sigma: float | None = None,
        affinity: str = "rbf",
        from_logits: bool = True,
        balance_weight: float = 0.0,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        if affinity not in ("rbf", "cosine"):
            raise ValueError(f"affinity must be 'rbf' or 'cosine', got {affinity!r}")
        self.sigma = None if sigma is None else float(sigma)
        self.affinity = affinity
        self.from_logits = bool(from_logits)
        self.balance_weight = float(balance_weight)
        self.eps = float(eps)

    def affinity_matrix(self, embeddings: Tensor) -> Tensor:
        if self.affinity == "cosine":
            z = F.normalize(embeddings, dim=-1)
            sim = (z @ z.T).clamp(min=-1.0, max=1.0)
            w = 0.5 * (sim + 1.0)
            return w
        sq_dists = _squared_euclidean(embeddings, embeddings)
        if self.sigma is None:
            with torch.no_grad():
                mean_sq = sq_dists.mean().clamp(min=self.eps)
            denom = 2.0 * mean_sq
        else:
            denom = 2.0 * (self.sigma ** 2)
        return torch.exp(-sq_dists / denom)

    def forward(self, embeddings: Tensor, assignment_scores: Tensor) -> Tensor:
        probs = F.softmax(assignment_scores, dim=-1) if self.from_logits else assignment_scores
        w = self.affinity_matrix(embeddings)
        degree = w.sum(dim=1)  # (N,)
        # assoc_k = p_k^T W p_k, vol_k = d^T p_k
        wp = w @ probs  # (N, K)
        assoc = (probs * wp).sum(dim=0)  # (K,)
        vol = degree @ probs  # (K,)
        ncut = (1.0 - assoc / (vol + self.eps)).sum()
        if self.balance_weight > 0.0:
            num_clusters = probs.shape[-1]
            cluster_share = probs.mean(dim=0)
            uniform = 1.0 / num_clusters
            balance = ((cluster_share - uniform) ** 2).sum() * num_clusters
            return ncut + self.balance_weight * balance
        return ncut


# ---- object detection losses --------------------------------------------------------------------

class IoULossObjective(nn.Module):
    """Bounding-box IoU / GIoU / CIoU localization loss."""

    def __init__(self, *, box_format: str = "xyxy", variant: str = "ciou", reduction: str = "mean") -> None:
        super().__init__()
        self.box_format = box_format
        self.variant = variant
        self.reduction = reduction

    def forward(self, pred_boxes: Tensor, target_boxes: Tensor) -> Tensor:
        per_box = elementwise_box_iou_loss(pred_boxes, target_boxes, box_format=self.box_format, variant=self.variant)
        if self.reduction == "mean":
            return per_box.mean()
        if self.reduction == "sum":
            return per_box.sum()
        if self.reduction == "none":
            return per_box
        raise ValueError(f"unknown reduction {self.reduction!r}")


class DETRLossObjective(nn.Module):
    """Hungarian bipartite matching object detection loss (DETR).

    Expects:
    - ``pred_logits``: ``(B, Q, C + 1)`` where index ``C`` is the no-object class.
    - ``pred_boxes``: ``(B, Q, 4)`` in normalized ``cxcywh`` format.
    - ``targets``: sequence of length ``B`` of dicts with ``"labels"`` ``(M_i,)`` and
      ``"boxes"`` ``(M_i, 4)`` in normalized ``cxcywh`` format.
    """

    def __init__(
        self,
        *,
        num_classes: int,
        cost_class: float = 1.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        eos_coef: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.cost_class = float(cost_class)
        self.cost_bbox = float(cost_bbox)
        self.cost_giou = float(cost_giou)
        self.eos_coef = float(eos_coef)
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[self.num_classes] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

    @torch.no_grad()
    def match(
        self, pred_logits: Tensor, pred_boxes: Tensor, targets: Sequence[Mapping[str, Tensor]]
    ) -> list[tuple[Tensor, Tensor]]:
        from scipy.optimize import linear_sum_assignment

        batch_size = pred_logits.shape[0]
        probs = pred_logits.softmax(dim=-1)
        indices: list[tuple[Tensor, Tensor]] = []
        for b in range(batch_size):
            tgt_labels = targets[b]["labels"].long()
            tgt_boxes = targets[b]["boxes"]
            if tgt_labels.numel() == 0:
                empty = torch.empty(0, dtype=torch.long, device=pred_logits.device)
                indices.append((empty, empty))
                continue
            cost_cls = -probs[b][:, tgt_labels]
            cost_l1 = torch.cdist(pred_boxes[b], tgt_boxes, p=1.0)
            cost_giou = -pairwise_generalized_box_iou(cxcywh_to_xyxy(pred_boxes[b]), cxcywh_to_xyxy(tgt_boxes))
            cost = self.cost_class * cost_cls + self.cost_bbox * cost_l1 + self.cost_giou * cost_giou
            row_ind, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())
            indices.append((
                torch.as_tensor(row_ind, dtype=torch.long, device=pred_logits.device),
                torch.as_tensor(col_ind, dtype=torch.long, device=pred_logits.device),
            ))
        return indices

    def forward(
        self,
        pred_logits: Tensor,
        pred_boxes: Tensor,
        targets: Sequence[Mapping[str, Tensor]],
        *,
        return_components: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        indices = self.match(pred_logits, pred_boxes, targets)
        device = pred_logits.device
        batch_size, num_queries, _ = pred_logits.shape

        # Classification targets default to no-object index = num_classes.
        target_classes = torch.full((batch_size, num_queries), self.num_classes, dtype=torch.long, device=device)
        matched_pred_boxes = []
        matched_tgt_boxes = []
        for b, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            target_classes[b, src_idx] = targets[b]["labels"].long()[tgt_idx]
            matched_pred_boxes.append(pred_boxes[b, src_idx])
            matched_tgt_boxes.append(targets[b]["boxes"][tgt_idx])

        weight = self.empty_weight.to(device=device, dtype=pred_logits.dtype)
        loss_ce = F.cross_entropy(pred_logits.transpose(1, 2), target_classes, weight=weight)

        if matched_pred_boxes:
            src_boxes = torch.cat(matched_pred_boxes, dim=0)
            tgt_boxes = torch.cat(matched_tgt_boxes, dim=0)
            loss_bbox = F.l1_loss(src_boxes, tgt_boxes, reduction="mean")
            loss_giou = elementwise_box_iou_loss(src_boxes, tgt_boxes, box_format="cxcywh", variant="giou").mean()
        else:
            zero = pred_boxes.sum() * 0.0
            loss_bbox = zero
            loss_giou = zero

        total = self.cost_class * loss_ce + self.cost_bbox * loss_bbox + self.cost_giou * loss_giou
        if return_components:
            return total, {"cls_loss": loss_ce.detach(), "l1_loss": loss_bbox.detach(), "giou_loss": loss_giou.detach()}
        return total


class YOLO26LossObjective(nn.Module):
    """Wrapper around Ultralytics YOLO26 detection criterion (``E2ELoss`` / ``v8DetectionLoss``).

    When initialized with an Ultralytics ``DetectionModel``, converts dictionary ``model.args`` to
    an ``IterableSimpleNamespace`` if needed and invokes ``model.init_criterion()``.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        from ultralytics.utils import IterableSimpleNamespace

        if isinstance(getattr(model, "args", None), dict):
            model.args = IterableSimpleNamespace(**model.args)
        self.criterion = model.init_criterion()

    def forward(
        self,
        preds: Any,
        batch: Mapping[str, Tensor],
        *,
        return_components: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        loss_vec, items = self.criterion(preds, dict(batch))
        total = loss_vec.sum()
        if return_components:
            if isinstance(items, Mapping):
                comps = {k: v.detach() if isinstance(v, Tensor) else torch.tensor(float(v)) for k, v in items.items()}
            else:
                comps = {"loss_vec": items.detach()}
            return total, comps
        return total


# ---- factory ------------------------------------------------------------------------------------

LOSS_CLASSES: dict[str, type[nn.Module]] = {
    "cross_entropy": CrossEntropyObjective,
    "hinge": HingeObjective,
    "top_k": TopKObjective,
    "mse": MSEObjective,
    "mae": MAEObjective,
    "differentiable_kmeans": DifferentiableKMeansObjective,
    "normalized_cut": NormalizedCutObjective,
    "iou_loss": IoULossObjective,
    "detr_loss": DETRLossObjective,
    "yolo26_loss": YOLO26LossObjective,
}


def build_loss(name: str, **kwargs: Any) -> nn.Module:
    """Instantiate a PyTorch loss module by canonical objective name."""
    key = name.strip().lower()
    if key not in LOSS_CLASSES:
        raise KeyError(f"unknown loss {name!r}; known: {', '.join(LOSS_CLASSES)}")
    return LOSS_CLASSES[key](**kwargs)
