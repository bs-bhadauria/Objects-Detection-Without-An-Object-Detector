"""Handcrafted classical feature extraction: masked HSV/Lab histograms, HOG, LBP, shape, and optional ORB/SIFT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from src.shape_features import ShapeMetrics


@dataclass
class HandcraftedFeatures:
    """Normalized handcrafted feature vectors for a candidate or reference region."""

    color_hist: np.ndarray
    hog_vec: np.ndarray
    lbp_hist: np.ndarray
    shape_vec: np.ndarray
    orb_descriptors: np.ndarray | None = None
    sift_descriptors: np.ndarray | None = None
    valid: bool = True
    invalid_reason: str = ""

    def is_finite(self) -> bool:
        """Verify all core feature arrays contain finite values."""
        return bool(
            np.all(np.isfinite(self.color_hist))
            and np.all(np.isfinite(self.hog_vec))
            and np.all(np.isfinite(self.lbp_hist))
            and np.all(np.isfinite(self.shape_vec))
        )


def letterbox_square(image: np.ndarray, target_size: int, pad_value: int = 0) -> np.ndarray:
    """Resize image preserving aspect ratio and pad to (target_size, target_size)."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Cannot letterbox an empty image.")
    scale = target_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    if image.ndim == 3:
        canvas = np.full((target_size, target_size, image.shape[2]), pad_value, dtype=image.dtype)
    else:
        canvas = np.full((target_size, target_size), pad_value, dtype=image.dtype)

    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def compute_masked_color_histogram(
    crop_hsv: np.ndarray,
    crop_lab: np.ndarray,
    mask: np.ndarray,
    hsv_bins: tuple[int, int] = (16, 16),
    lab_bins: tuple[int, int] = (12, 12),
) -> np.ndarray:
    """Compute L1-normalized concatenated HSV (H,S) + Lab (a,b) histograms within mask."""
    hsv_hist = cv2.calcHist(
        [crop_hsv], [0, 1], mask, [int(hsv_bins[0]), int(hsv_bins[1])], [0, 180, 0, 256]
    ).flatten().astype(np.float32)
    lab_hist = cv2.calcHist(
        [crop_lab], [1, 2], mask, [int(lab_bins[0]), int(lab_bins[1])], [0, 256, 0, 256]
    ).flatten().astype(np.float32)

    hsv_sum = float(hsv_hist.sum())
    if hsv_sum > 0.0:
        hsv_hist /= hsv_sum
    lab_sum = float(lab_hist.sum())
    if lab_sum > 0.0:
        lab_hist /= lab_sum

    combined = np.concatenate([hsv_hist * 0.5, lab_hist * 0.5]).astype(np.float32)
    total = float(combined.sum())
    if total > 0.0:
        combined /= total
    return combined


def compute_hog_vector(
    crop_gray: np.ndarray,
    crop_mask: np.ndarray,
    crop_size: int = 64,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Compute L2-normalized HOG descriptor on masked, aspect-preserving padded crop."""
    masked_gray = cv2.bitwise_and(crop_gray, crop_gray, mask=crop_mask)
    padded = letterbox_square(masked_gray, target_size=crop_size, pad_value=0)
    vec = hog(
        padded,
        orientations=int(orientations),
        pixels_per_cell=(int(pixels_per_cell[0]), int(pixels_per_cell[1])),
        cells_per_block=(int(cells_per_block[0]), int(cells_per_block[1])),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def compute_lbp_histogram(
    crop_gray: np.ndarray,
    crop_mask: np.ndarray,
    crop_size: int = 64,
    points: int = 8,
    radius: int = 1,
    method: str = "uniform",
) -> np.ndarray:
    """Compute L1-normalized LBP texture histogram over foreground mask pixels."""
    padded_gray = letterbox_square(crop_gray, target_size=crop_size, pad_value=0)
    padded_mask = letterbox_square(crop_mask, target_size=crop_size, pad_value=0)
    lbp = local_binary_pattern(padded_gray, P=int(points), R=int(radius), method=method)

    n_bins = int(points) + 2 if method == "uniform" else int(2**points)
    fg_vals = lbp[padded_mask > 0]
    if fg_vals.size == 0:
        return np.zeros(n_bins, dtype=np.float32)

    hist, _ = np.histogram(fg_vals, bins=n_bins, range=(0, n_bins))
    hist = hist.astype(np.float32)
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def extract_orb_descriptors(
    crop_gray: np.ndarray, crop_mask: np.ndarray, n_features: int = 500
) -> np.ndarray | None:
    """Extract ORB local descriptors within mask (returns None if no keypoints found)."""
    orb = cv2.ORB_create(nfeatures=int(n_features))
    _, desc = orb.detectAndCompute(crop_gray, crop_mask)
    return desc


def extract_sift_descriptors(crop_gray: np.ndarray, crop_mask: np.ndarray) -> np.ndarray | None:
    """Extract SIFT local descriptors if SIFT is available in installed OpenCV."""
    if not hasattr(cv2, "SIFT_create"):
        return None
    sift = cv2.SIFT_create()
    _, desc = sift.detectAndCompute(crop_gray, crop_mask)
    return desc


def extract_region_features(
    crop_hsv: np.ndarray,
    crop_lab: np.ndarray,
    crop_gray: np.ndarray,
    crop_mask: np.ndarray,
    shape: ShapeMetrics,
    config: dict[str, Any],
) -> HandcraftedFeatures:
    """Extract all configured handcrafted descriptors for a region."""
    feat_cfg = config.get("features", {})
    if crop_gray.size == 0 or np.count_nonzero(crop_mask) < 16:
        return HandcraftedFeatures(
            color_hist=np.zeros(1, dtype=np.float32),
            hog_vec=np.zeros(1, dtype=np.float32),
            lbp_hist=np.zeros(1, dtype=np.float32),
            shape_vec=shape.to_vector(),
            valid=False,
            invalid_reason="Region too small or empty foreground mask",
        )

    crop_size = int(feat_cfg.get("crop_size", 64))
    hsv_bins = tuple(feat_cfg.get("hsv_bins", [16, 16]))
    lab_bins = tuple(feat_cfg.get("lab_bins", [12, 12]))

    color_hist = compute_masked_color_histogram(
        crop_hsv, crop_lab, crop_mask, hsv_bins=hsv_bins, lab_bins=lab_bins
    )
    hog_vec = compute_hog_vector(
        crop_gray,
        crop_mask,
        crop_size=crop_size,
        orientations=int(feat_cfg.get("hog_orientations", 9)),
        pixels_per_cell=tuple(feat_cfg.get("hog_pixels_per_cell", [8, 8])),
        cells_per_block=tuple(feat_cfg.get("hog_cells_per_block", [2, 2])),
    )
    lbp_hist = compute_lbp_histogram(
        crop_gray,
        crop_mask,
        crop_size=crop_size,
        points=int(feat_cfg.get("lbp_points", 8)),
        radius=int(feat_cfg.get("lbp_radius", 1)),
        method=str(feat_cfg.get("lbp_method", "uniform")),
    )
    shape_vec = shape.to_vector()

    orb_desc = (
        extract_orb_descriptors(crop_gray, crop_mask)
        if feat_cfg.get("orb_enabled", False)
        else None
    )
    sift_desc = (
        extract_sift_descriptors(crop_gray, crop_mask)
        if feat_cfg.get("sift_enabled", False)
        else None
    )

    feats = HandcraftedFeatures(
        color_hist=color_hist,
        hog_vec=hog_vec,
        lbp_hist=lbp_hist,
        shape_vec=shape_vec,
        orb_descriptors=orb_desc,
        sift_descriptors=sift_desc,
        valid=True,
    )
    if not feats.is_finite():
        feats.valid = False
        feats.invalid_reason = "Non-finite descriptor values encountered"
    return feats
