"""Touching-instance separation via Euclidean distance transform and marker-controlled watershed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import maximum_filter

from src.shape_features import compute_mask_shape


@dataclass
class WatershedResult:
    """Per-instance binary masks and debug visualizations from watershed separation."""

    instance_masks: list[np.ndarray]
    distance_map: np.ndarray
    markers: np.ndarray
    boundary_overlay: np.ndarray
    split_applied: bool


def find_distance_peaks(
    dist_map: np.ndarray,
    component_mask: np.ndarray,
    threshold_ratio: float = 0.42,
    min_peak_distance: int = 25,
) -> np.ndarray:
    """Identify local maxima peaks inside a foreground component as watershed seeds."""
    masked_dist = np.where(component_mask > 0, dist_map, 0.0)
    max_val = float(masked_dist.max())
    if max_val <= 0.0:
        return np.zeros_like(component_mask, dtype=np.uint8)

    # Smooth slightly to avoid multiple noisy peaks on flat distance plateaus
    smoothed = cv2.GaussianBlur(masked_dist, (5, 5), 0)
    size = max(3, int(min_peak_distance))
    if size % 2 == 0:
        size += 1
    local_max = maximum_filter(smoothed, size=size, mode="constant", cval=0.0)
    peaks = (smoothed == local_max) & (smoothed >= threshold_ratio * max_val) & (component_mask > 0)

    seed_mask = np.where(peaks, 255, 0).astype(np.uint8)
    # Dilate seeds slightly so each marker is a stable connected region
    seed_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    seed_mask = cv2.dilate(seed_mask, seed_kernel, iterations=1)
    return cv2.bitwise_and(seed_mask, component_mask)


def separate_touching_instances(
    bgr_image: np.ndarray,
    foreground_mask: np.ndarray,
    config: dict[str, Any],
) -> WatershedResult:
    """Separate touching fruit components using distance transform + marker-controlled watershed."""
    ws_cfg = config.get("watershed", {})
    reg_cfg = config.get("regions", {})
    h, w = foreground_mask.shape[:2]
    img_area = float(h * w)

    enabled = bool(ws_cfg.get("enabled", True))
    min_split_area = float(ws_cfg.get("min_area_for_split_ratio", 0.015)) * img_area
    min_valid_area = float(reg_cfg.get("min_area_ratio", 0.002)) * img_area
    dist_ratio = float(ws_cfg.get("distance_threshold_ratio", 0.42))
    base_peak_dist = int(ws_cfg.get("min_peak_distance", 25))
    min_peak_dist = max(base_peak_dist, int(0.055 * min(h, w)))
    bg_dilate_iters = int(ws_cfg.get("sure_bg_dilate_iterations", 3))

    dist_map = cv2.distanceTransform(foreground_mask, cv2.DIST_L2, 5)
    num_labels, labels = cv2.connectedComponents(foreground_mask)

    instance_masks: list[np.ndarray] = []
    combined_markers = np.zeros((h, w), dtype=np.int32)
    boundary_overlay = bgr_image.copy()
    split_applied = False
    next_marker_offset = 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for comp_id in range(1, num_labels):
        comp_mask = np.where(labels == comp_id, 255, 0).astype(np.uint8)
        comp_area = float(np.count_nonzero(comp_mask))
        if comp_area < min_valid_area:
            continue

        shape = compute_mask_shape(comp_mask)
        needs_split = enabled and (
            comp_area >= min_split_area or (shape is not None and shape.solidity < 0.85)
        )

        if not needs_split:
            instance_masks.append(comp_mask)
            combined_markers[comp_mask > 0] = next_marker_offset + 1
            next_marker_offset += 1
            continue

        sure_fg = find_distance_peaks(
            dist_map, comp_mask, threshold_ratio=dist_ratio, min_peak_distance=min_peak_dist
        )
        n_seeds, seed_labels = cv2.connectedComponents(sure_fg)

        if n_seeds <= 2:
            # 0 or 1 seed -> keep component unsplit
            instance_masks.append(comp_mask)
            combined_markers[comp_mask > 0] = next_marker_offset + 1
            next_marker_offset += 1
            continue

        split_applied = True
        sure_bg = cv2.dilate(comp_mask, kernel, iterations=bg_dilate_iters)
        unknown = cv2.subtract(sure_bg, sure_fg)

        markers = seed_labels.copy() + 1  # Background becomes 1; seeds become >= 2
        markers[unknown == 255] = 0
        # Outside sure_bg is definitely background (1)
        markers[sure_bg == 0] = 1

        ws_markers = cv2.watershed(bgr_image.copy(), markers)
        boundary_overlay[ws_markers == -1] = (0, 255, 255)

        for m_id in range(2, n_seeds + 1):
            inst_mask = np.where(ws_markers == m_id, 255, 0).astype(np.uint8)
            inst_mask = cv2.bitwise_and(inst_mask, comp_mask)
            if float(np.count_nonzero(inst_mask)) >= min_valid_area:
                instance_masks.append(inst_mask)
                combined_markers[inst_mask > 0] = next_marker_offset + 1
                next_marker_offset += 1

    return WatershedResult(
        instance_masks=instance_masks,
        distance_map=dist_map,
        markers=combined_markers,
        boundary_overlay=boundary_overlay,
        split_applied=split_applied,
    )
