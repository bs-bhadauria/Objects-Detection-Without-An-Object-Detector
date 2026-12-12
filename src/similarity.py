"""Feature-appropriate similarity functions and configurable weighted score fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.feature_extraction import HandcraftedFeatures


@dataclass(frozen=True)
class SimilarityBreakdown:
    """Normalized [0, 1] similarity components and weighted total."""

    total: float
    color: float
    hog: float
    lbp: float
    shape: float

    def to_dict(self) -> dict[str, float]:
        return {
            "total": round(self.total, 4),
            "color": round(self.color, 4),
            "hog": round(self.hog, 4),
            "lbp": round(self.lbp, 4),
            "shape": round(self.shape, 4),
        }


def histogram_bhattacharyya_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    """Convert Bhattacharyya distance in [0, 1] to similarity in [0, 1]."""
    if h1.shape != h2.shape or h1.size == 0:
        return 0.0
    a = h1.astype(np.float32)
    b = h2.astype(np.float32)
    if float(a.sum()) <= 0.0 or float(b.sum()) <= 0.0:
        return 0.0
    dist = float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))
    return float(np.clip(1.0 - dist, 0.0, 1.0))


def cosine_similarity_unit(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute cosine similarity mapped to [0, 1]."""
    if v1.shape != v2.shape or v1.size == 0:
        return 0.0
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-8 or n2 <= 1e-8:
        return 0.0
    cos = float(np.dot(v1, v2) / (n1 * n2))
    return float(np.clip(0.5 * (cos + 1.0), 0.0, 1.0))


def shape_similarity(s1: np.ndarray, s2: np.ndarray, scale: float = 1.5) -> float:
    """Convert Euclidean distance between bounded shape vectors into [0, 1] similarity."""
    if s1.shape != s2.shape or s1.size == 0:
        return 0.0
    dist = float(np.linalg.norm(s1 - s2))
    return float(np.exp(-dist / max(1e-6, float(scale))))


def compute_pairwise_similarity(
    candidate: HandcraftedFeatures,
    reference: HandcraftedFeatures,
    config: dict[str, Any],
) -> SimilarityBreakdown:
    """Compute weighted similarity between candidate and reference descriptors."""
    match_cfg = config.get("matching", {})
    weights = match_cfg.get("weights", {})
    w_color = float(weights.get("color", 0.50))
    w_hog = float(weights.get("hog", 0.20))
    w_lbp = float(weights.get("lbp", 0.20))
    w_shape = float(weights.get("shape", 0.10))

    w_sum = w_color + w_hog + w_lbp + w_shape
    if w_sum <= 0.0:
        raise ValueError("Matching weights must sum to a positive value.")
    w_color /= w_sum
    w_hog /= w_sum
    w_lbp /= w_sum
    w_shape /= w_sum

    s_color = histogram_bhattacharyya_similarity(candidate.color_hist, reference.color_hist)
    s_hog = cosine_similarity_unit(candidate.hog_vec, reference.hog_vec)
    s_lbp = histogram_bhattacharyya_similarity(candidate.lbp_hist, reference.lbp_hist)
    s_shape = shape_similarity(
        candidate.shape_vec,
        reference.shape_vec,
        scale=float(match_cfg.get("shape_distance_scale", 1.5)),
    )

    total = w_color * s_color + w_hog * s_hog + w_lbp * s_lbp + w_shape * s_shape
    return SimilarityBreakdown(
        total=float(np.clip(total, 0.0, 1.0)),
        color=s_color,
        hog=s_hog,
        lbp=s_lbp,
        shape=s_shape,
    )
