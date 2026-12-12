"""Convert instance masks into filtered CandidateRegion proposals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.preprocessing import PreprocessedImage
from src.shape_features import ShapeMetrics, compute_contour_shape


@dataclass
class CandidateRegion:
    """A localized candidate object region with its crop, mask, and shape metrics."""

    region_id: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in preprocessed coordinates
    crop_bgr: np.ndarray
    crop_hsv: np.ndarray
    crop_lab: np.ndarray
    crop_gray: np.ndarray
    crop_mask: np.ndarray
    shape: ShapeMetrics
    partial: bool
    mask_occupancy: float


def filter_and_propose_regions(
    pre: PreprocessedImage,
    instance_masks: list[np.ndarray],
    config: dict[str, Any],
) -> list[CandidateRegion]:
    """Filter instance masks by scale-aware geometry and build CandidateRegion objects."""
    reg_cfg = config.get("regions", {})
    h, w = pre.bgr.shape[:2]
    img_area = float(h * w)

    min_area = float(reg_cfg.get("min_area_ratio", 0.002)) * img_area
    max_area = float(reg_cfg.get("max_area_ratio", 0.45)) * img_area
    min_circ = float(reg_cfg.get("min_circularity", 0.25))
    min_solid = float(reg_cfg.get("min_solidity", 0.55))
    min_ar = float(reg_cfg.get("min_aspect_ratio", 0.45))
    max_ar = float(reg_cfg.get("max_aspect_ratio", 2.20))
    retain_border = bool(reg_cfg.get("retain_border_regions", True))

    candidates: list[CandidateRegion] = []
    next_id = 1

    for mask in instance_masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        shape = compute_contour_shape(largest, (h, w))

        if shape.area < min_area or shape.area > max_area:
            continue
        if shape.circularity < min_circ:
            continue
        if shape.solidity < min_solid:
            continue
        if shape.aspect_ratio < min_ar or shape.aspect_ratio > max_ar:
            continue
        if shape.border_touching and not retain_border:
            continue

        x1, y1, x2, y2 = shape.bbox
        if x2 <= x1 or y2 <= y1:
            continue

        crop_mask = mask[y1:y2, x1:x2]
        occupancy = float(np.count_nonzero(crop_mask)) / float(crop_mask.size)
        if occupancy < 0.15:
            continue

        candidates.append(
            CandidateRegion(
                region_id=next_id,
                bbox=(x1, y1, x2, y2),
                crop_bgr=pre.bgr[y1:y2, x1:x2],
                crop_hsv=pre.hsv[y1:y2, x1:x2],
                crop_lab=pre.lab[y1:y2, x1:x2],
                crop_gray=pre.gray[y1:y2, x1:x2],
                crop_mask=crop_mask,
                shape=shape,
                partial=shape.border_touching,
                mask_occupancy=occupancy,
            )
        )
        next_id += 1

    return candidates
