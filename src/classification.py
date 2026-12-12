"""Classification decision logic, unknown rejection, and careful duplicate suppression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.descriptor_database import ReferenceDatabase
from src.feature_extraction import HandcraftedFeatures
from src.region_proposals import CandidateRegion
from src.similarity import SimilarityBreakdown, compute_pairwise_similarity


@dataclass
class ClassifiedInstance:
    """Final classified candidate region."""

    instance_id: int
    label: str  # "apple", "orange", or "unknown"
    bbox: tuple[int, int, int, int]
    similarity: float
    class_scores: dict[str, float]
    breakdown: SimilarityBreakdown | None
    status: str  # "accepted", "partial", or "rejected_unknown"
    rejection_reason: str = ""


def _aggregate_class_score(scores: list[float], mode: str = "top_k_mean", top_k: int = 2) -> float:
    """Aggregate candidate-to-reference similarities for a single class."""
    if not scores:
        return 0.0
    ordered = sorted(scores, reverse=True)
    if mode == "max":
        return ordered[0]
    k = max(1, min(int(top_k), len(ordered)))
    return sum(ordered[:k]) / float(k)


def classify_candidate(
    candidate: CandidateRegion,
    features: HandcraftedFeatures,
    db: ReferenceDatabase,
    config: dict[str, Any],
) -> ClassifiedInstance:
    """Classify a candidate region as apple, orange, or unknown."""
    match_cfg = config.get("matching", {})
    min_sim = float(match_cfg.get("minimum_similarity", 0.52))
    min_margin = float(match_cfg.get("minimum_class_margin", 0.03))
    agg_mode = str(match_cfg.get("aggregation", "top_k_mean"))
    top_k = int(match_cfg.get("top_k", 2))

    if not features.valid or not features.is_finite():
        return ClassifiedInstance(
            instance_id=candidate.region_id,
            label="unknown",
            bbox=candidate.bbox,
            similarity=0.0,
            class_scores={},
            breakdown=None,
            status="rejected_unknown",
            rejection_reason=features.invalid_reason or "invalid_features",
        )

    class_scores: dict[str, float] = {}
    best_breakdowns: dict[str, SimilarityBreakdown] = {}

    for cls in db.classes():
        cls_entries = db.by_class(cls)
        breakdowns = [
            compute_pairwise_similarity(features, entry.features, config)
            for entry in cls_entries
        ]
        totals = [b.total for b in breakdowns]
        class_scores[cls] = _aggregate_class_score(totals, mode=agg_mode, top_k=top_k)
        best_idx = max(range(len(breakdowns)), key=lambda i: breakdowns[i].total)
        best_breakdowns[cls] = breakdowns[best_idx]

    if not class_scores:
        return ClassifiedInstance(
            instance_id=candidate.region_id,
            label="unknown",
            bbox=candidate.bbox,
            similarity=0.0,
            class_scores={},
            breakdown=None,
            status="rejected_unknown",
            rejection_reason="empty_reference_database",
        )

    ranked = sorted(class_scores.items(), key=lambda kv: kv[1], reverse=True)
    best_cls, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = best_score - second_score

    if best_score < min_sim:
        return ClassifiedInstance(
            instance_id=candidate.region_id,
            label="unknown",
            bbox=candidate.bbox,
            similarity=best_score,
            class_scores=class_scores,
            breakdown=best_breakdowns.get(best_cls),
            status="rejected_unknown",
            rejection_reason=f"below_min_similarity ({best_score:.3f} < {min_sim:.3f})",
        )

    if len(ranked) > 1 and margin < min_margin:
        return ClassifiedInstance(
            instance_id=candidate.region_id,
            label="unknown",
            bbox=candidate.bbox,
            similarity=best_score,
            class_scores=class_scores,
            breakdown=best_breakdowns.get(best_cls),
            status="rejected_unknown",
            rejection_reason=f"below_class_margin ({margin:.3f} < {min_margin:.3f})",
        )

    status = "partial" if candidate.partial else "accepted"
    return ClassifiedInstance(
        instance_id=candidate.region_id,
        label=best_cls,
        bbox=candidate.bbox,
        similarity=best_score,
        class_scores=class_scores,
        breakdown=best_breakdowns.get(best_cls),
        status=status,
    )


def compute_box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union of two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / float(union) if union > 0 else 0.0


def _containment_ratio(box_inner: tuple[int, int, int, int], box_outer: tuple[int, int, int, int]) -> float:
    """Fraction of box_inner area that lies inside box_outer."""
    x1 = max(box_inner[0], box_outer[0])
    y1 = max(box_inner[1], box_outer[1])
    x2 = min(box_inner[2], box_outer[2])
    y2 = min(box_inner[3], box_outer[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_inner = max(1, (box_inner[2] - box_inner[0]) * (box_inner[3] - box_inner[1]))
    return inter / float(area_inner)


def suppress_duplicate_instances(
    instances: list[ClassifiedInstance],
    iou_threshold: float = 0.85,
    containment_threshold: float = 0.75,
) -> list[ClassifiedInstance]:
    """Suppress near-duplicate or nested fragment boxes without suppressing touching distinct fruits."""
    ordered = sorted(instances, key=lambda inst: inst.similarity, reverse=True)
    kept: list[ClassifiedInstance] = []
    for inst in ordered:
        duplicate = any(
            compute_box_iou(inst.bbox, k.bbox) >= iou_threshold
            or (
                inst.label == k.label
                and _containment_ratio(inst.bbox, k.bbox) >= containment_threshold
            )
            for k in kept
        )
        if not duplicate:
            kept.append(inst)

    # Re-number instance IDs cleanly in top-to-bottom, left-to-right order
    kept.sort(key=lambda inst: (inst.bbox[1], inst.bbox[0]))
    for idx, inst in enumerate(kept, start=1):
        inst.instance_id = idx
    return kept
