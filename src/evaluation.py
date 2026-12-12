"""Evaluation against manually verified ground truth (IoU, counting error, classification metrics)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.classification import compute_box_iou


def evaluate_prediction(
    prediction: dict[str, Any],
    ground_truth_path: str | Path,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compare pipeline output dictionary against a manually verified ground-truth JSON."""
    gt_file = Path(ground_truth_path)
    if not gt_file.exists():
        raise FileNotFoundError(f"Ground truth file not found: {gt_file}")
    with gt_file.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    gt_instances = gt.get("instances", [])
    pred_instances = prediction.get("instances", [])

    # Greedy IoU matching
    pairs: list[tuple[float, int, int]] = []
    for p_idx, p in enumerate(pred_instances):
        p_box = tuple(p["bbox"])
        for g_idx, g in enumerate(gt_instances):
            g_box = tuple(g["bbox"])
            iou = compute_box_iou(p_box, g_box)
            if iou >= iou_threshold:
                pairs.append((iou, p_idx, g_idx))

    pairs.sort(key=lambda item: item[0], reverse=True)
    matched_preds: set[int] = set()
    matched_gts: set[int] = set()
    matches: list[dict[str, Any]] = []

    for iou, p_idx, g_idx in pairs:
        if p_idx in matched_preds or g_idx in matched_gts:
            continue
        matched_preds.add(p_idx)
        matched_gts.add(g_idx)
        p_label = pred_instances[p_idx]["label"]
        g_label = gt_instances[g_idx]["label"]
        matches.append(
            {
                "pred_id": pred_instances[p_idx]["id"],
                "gt_index": g_idx,
                "iou": round(iou, 4),
                "pred_label": p_label,
                "gt_label": g_label,
                "label_correct": p_label == g_label,
            }
        )

    correct_labels = sum(1 for m in matches if m["label_correct"])
    incorrect_labels = sum(
        1 for m in matches if not m["label_correct"] and m["pred_label"] != "unknown"
    )
    unknown_matched = sum(1 for m in matches if m["pred_label"] == "unknown")

    actual_counts = {
        "apple": sum(1 for g in gt_instances if g["label"] == "apple"),
        "orange": sum(1 for g in gt_instances if g["label"] == "orange"),
    }
    actual_counts["total"] = actual_counts["apple"] + actual_counts["orange"]

    pred_counts = prediction.get("counts", {})
    count_error = {
        "apple_abs_err": abs(int(pred_counts.get("apple", 0)) - actual_counts["apple"]),
        "orange_abs_err": abs(int(pred_counts.get("orange", 0)) - actual_counts["orange"]),
        "total_abs_err": abs(int(pred_counts.get("total_accepted", 0)) - actual_counts["total"]),
    }

    mean_iou = (
        round(sum(m["iou"] for m in matches) / float(len(matches)), 4) if matches else 0.0
    )

    return {
        "image": prediction.get("image"),
        "ground_truth": str(gt_file),
        "iou_threshold": iou_threshold,
        "actual_counts": actual_counts,
        "predicted_counts": pred_counts,
        "count_error": count_error,
        "localized_matches": len(matches),
        "missed_gt": len(gt_instances) - len(matched_gts),
        "false_positives": len(pred_instances) - len(matched_preds),
        "correct_labels": correct_labels,
        "incorrect_labels": incorrect_labels,
        "unknown_matched": unknown_matched,
        "mean_matched_iou": mean_iou,
        "processing_time_ms": prediction.get("processing_time_ms"),
    }
