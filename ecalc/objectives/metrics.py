"""Task evaluation metrics for classification, regression, object detection, and clustering.

Optional module requiring ``torch`` (installed via ``ecalc[capture]``).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor

from .losses import pairwise_box_iou


def classification_metrics(
    logits: Tensor,
    targets: Tensor,
    *,
    top_k: int = 5,
) -> dict[str, float]:
    """Accuracy, Top-K accuracy, and macro Precision / Recall / F1 from logits ``(N, C)``."""
    logits = logits.detach().cpu()
    targets = targets.detach().cpu().long()
    n, num_classes = logits.shape
    if n == 0:
        return {"accuracy": 0.0, "top_k": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    preds = logits.argmax(dim=1)
    accuracy = float((preds == targets).float().mean().item())

    k_eff = min(max(1, int(top_k)), num_classes)
    topk_idx = logits.topk(k_eff, dim=1).indices
    topk_acc = float((topk_idx == targets.unsqueeze(1)).any(dim=1).float().mean().item())

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    present_classes = sorted(set(targets.tolist()) | set(preds.tolist()))
    for cls in present_classes:
        tp = int(((preds == cls) & (targets == cls)).sum().item())
        fp = int(((preds == cls) & (targets != cls)).sum().item())
        fn = int(((preds != cls) & (targets == cls)).sum().item())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    return {
        "accuracy": accuracy,
        "top_k": topk_acc,
        "precision": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall": sum(recalls) / len(recalls) if recalls else 0.0,
        "f1": sum(f1s) / len(f1s) if f1s else 0.0,
    }


def regression_metrics(predictions: Tensor, targets: Tensor) -> dict[str, float]:
    """MSE and MAE between predictions and targets."""
    diff = predictions.detach().float().cpu() - targets.detach().float().cpu()
    return {
        "mse": float(diff.pow(2).mean().item()),
        "mae": float(diff.abs().mean().item()),
    }


def clustering_metrics(labels_true: Tensor | Sequence[int], labels_pred: Tensor | Sequence[int]) -> dict[str, float]:
    """Rand Index, Purity, and V-measure (harmonic mean of homogeneity and completeness)."""
    y_true = torch.as_tensor(labels_true, dtype=torch.long).detach().cpu().view(-1)
    y_pred = torch.as_tensor(labels_pred, dtype=torch.long).detach().cpu().view(-1)
    n = int(y_true.numel())
    if n != int(y_pred.numel()):
        raise ValueError(f"labels_true ({n}) and labels_pred ({y_pred.numel()}) must have equal length")
    if n == 0:
        return {"rand_index": 0.0, "purity": 0.0, "v_measure": 0.0}

    true_classes, true_inv = torch.unique(y_true, return_inverse=True)
    pred_clusters, pred_inv = torch.unique(y_pred, return_inverse=True)
    c = int(true_classes.numel())
    k = int(pred_clusters.numel())

    contingency = torch.zeros((c, k), dtype=torch.long)
    contingency.index_put_((true_inv, pred_inv), torch.ones(n, dtype=torch.long), accumulate=True)

    # Purity: sum_k max_c n_ck / N
    purity = float(contingency.max(dim=0).values.sum().item()) / n

    # Rand Index using pair counts from contingency matrix.
    if n < 2:
        rand_index = 1.0
    else:
        comb2 = lambda x: x * (x - 1) // 2
        total_pairs = comb2(n)
        tp = int(comb2(contingency).sum().item())
        same_true = int(comb2(contingency.sum(dim=1)).sum().item())
        same_pred = int(comb2(contingency.sum(dim=0)).sum().item())
        fp = same_pred - tp
        fn = same_true - tp
        tn = total_pairs - tp - fp - fn
        rand_index = (tp + tn) / total_pairs

    # Entropy, homogeneity, completeness, and V-measure.
    def _entropy(counts: Tensor) -> float:
        probs = counts[counts > 0].double() / float(counts.sum().item())
        return float(-(probs * torch.log(probs)).sum().item())

    h_c = _entropy(contingency.sum(dim=1))
    h_k = _entropy(contingency.sum(dim=0))

    h_c_given_k = 0.0
    col_sums = contingency.sum(dim=0)
    for j in range(k):
        nk = int(col_sums[j].item())
        if nk > 0:
            h_c_given_k += (nk / n) * _entropy(contingency[:, j])

    h_k_given_c = 0.0
    row_sums = contingency.sum(dim=1)
    for i in range(c):
        nc = int(row_sums[i].item())
        if nc > 0:
            h_k_given_c += (nc / n) * _entropy(contingency[i, :])

    homogeneity = 1.0 if h_c == 0.0 else max(0.0, min(1.0, 1.0 - h_c_given_k / h_c))
    completeness = 1.0 if h_k == 0.0 else max(0.0, min(1.0, 1.0 - h_k_given_c / h_k))
    v_measure = (
        0.0
        if (homogeneity + completeness) == 0.0
        else 2.0 * homogeneity * completeness / (homogeneity + completeness)
    )
    return {
        "rand_index": float(rand_index),
        "purity": float(purity),
        "v_measure": float(v_measure),
    }


def _average_precision(recalls: list[float], precisions: list[float]) -> float:
    """Area under the precision-recall curve using monotonic precision envelope."""
    if not recalls:
        return 0.0
    mrec = [0.0, *recalls, 1.0]
    mpre = [1.0, *precisions, 0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(len(mrec) - 1):
        if mrec[i + 1] != mrec[i]:
            ap += (mrec[i + 1] - mrec[i]) * mpre[i + 1]
    return ap


def detection_metrics(
    predictions: Sequence[dict[str, Tensor]],
    ground_truths: Sequence[dict[str, Tensor]],
    *,
    iou_thresholds: Sequence[float] = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
) -> dict[str, float]:
    """Compute mean matched IoU, AP@0.5 (``ap``), and mAP across ``iou_thresholds`` (``map``).

    Each item in ``predictions`` has ``boxes`` ``(P, 4)`` (``xyxy``), ``scores`` ``(P,)``,
    ``labels`` ``(P,)``; each item in ``ground_truths`` has ``boxes`` ``(G, 4)`` and ``labels``
    ``(G,)``.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have equal length")

    classes: set[int] = set()
    for gt in ground_truths:
        classes.update(gt["labels"].detach().cpu().long().tolist())
    if not classes:
        return {"iou": 0.0, "ap": 0.0, "map": 0.0}

    matched_ious: list[float] = []
    aps_by_thresh: dict[float, list[float]] = {float(t): [] for t in iou_thresholds}

    for cls in sorted(classes):
        gt_per_img: dict[int, Tensor] = {}
        total_gt = 0
        det_records: list[tuple[float, int, Tensor]] = []
        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            gt_mask = gt["labels"].detach().cpu().long() == cls
            gt_boxes = gt["boxes"].detach().cpu().float()[gt_mask]
            gt_per_img[img_idx] = gt_boxes
            total_gt += int(gt_boxes.shape[0])

            pred_mask = pred["labels"].detach().cpu().long() == cls
            p_boxes = pred["boxes"].detach().cpu().float()[pred_mask]
            p_scores = pred["scores"].detach().cpu().float()[pred_mask]
            for score, box in zip(p_scores.tolist(), p_boxes):
                det_records.append((score, img_idx, box))

        if total_gt == 0:
            continue
        det_records.sort(key=lambda item: item[0], reverse=True)

        for thresh_idx, thresh in enumerate(iou_thresholds):
            matched_flags = {img_idx: [False] * int(boxes.shape[0]) for img_idx, boxes in gt_per_img.items()}
            tp_list: list[int] = []
            fp_list: list[int] = []
            for _score, img_idx, p_box in det_records:
                g_boxes = gt_per_img[img_idx]
                if g_boxes.shape[0] == 0:
                    tp_list.append(0)
                    fp_list.append(1)
                    continue
                ious, _ = pairwise_box_iou(p_box.unsqueeze(0), g_boxes)
                ious_1d = ious.squeeze(0)
                best_iou, best_j = float(ious_1d.max().item()), int(ious_1d.argmax().item())
                if best_iou >= thresh and not matched_flags[img_idx][best_j]:
                    matched_flags[img_idx][best_j] = True
                    tp_list.append(1)
                    fp_list.append(0)
                    if thresh_idx == 0:
                        matched_ious.append(best_iou)
                else:
                    tp_list.append(0)
                    fp_list.append(1)

            cum_tp = 0
            cum_fp = 0
            recalls: list[float] = []
            precisions: list[float] = []
            for tp, fp in zip(tp_list, fp_list):
                cum_tp += tp
                cum_fp += fp
                recalls.append(cum_tp / total_gt)
                precisions.append(cum_tp / max(1, cum_tp + cum_fp))
            aps_by_thresh[float(thresh)].append(_average_precision(recalls, precisions))

    first_thresh = float(iou_thresholds[0])
    ap_first = sum(aps_by_thresh[first_thresh]) / len(aps_by_thresh[first_thresh]) if aps_by_thresh[first_thresh] else 0.0
    per_thresh_means = [
        sum(vals) / len(vals) for vals in aps_by_thresh.values() if vals
    ]
    mean_ap = sum(per_thresh_means) / len(per_thresh_means) if per_thresh_means else 0.0
    mean_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0
    return {
        "iou": float(mean_iou) if math.isfinite(mean_iou) else 0.0,
        "ap": float(ap_first),
        "map": float(mean_ap),
    }
