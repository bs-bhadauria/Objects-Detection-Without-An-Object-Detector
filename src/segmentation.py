"""Classical foreground segmentation: multi-range HSV, Lab chroma, GrabCut fallback, and morphology."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.preprocessing import PreprocessedImage


@dataclass
class SegmentationResult:
    """Outputs and debug masks from foreground segmentation."""

    mask: np.ndarray
    hsv_mask: np.ndarray | None
    lab_mask: np.ndarray | None
    grabcut_mask: np.ndarray | None
    method_used: str


def build_hsv_mask(hsv: np.ndarray, hsv_ranges: dict[str, dict[str, list[int]]]) -> np.ndarray:
    """Combine configured HSV color ranges (handling red hue wrap-around via multiple ranges)."""
    combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for bounds in hsv_ranges.values():
        lower = np.array(bounds["lower"], dtype=np.uint8)
        upper = np.array(bounds["upper"], dtype=np.uint8)
        part = cv2.inRange(hsv, lower, upper)
        combined = cv2.bitwise_or(combined, part)
    return combined


def build_lab_chroma_mask(lab: np.ndarray, chroma_min: float) -> np.ndarray:
    """Segment colorful foreground pixels by distance from neutral gray (a=128, b=128) in Lab."""
    a = lab[:, :, 1].astype(np.float32) - 128.0
    b = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.sqrt(a * a + b * b)
    mask = np.where(chroma >= float(chroma_min), 255, 0).astype(np.uint8)
    return mask


def build_border_background_mask(
    lab: np.ndarray,
    chroma_std_max: float = 10.0,
    lab_dist_min: float = 28.0,
    min_l: float = 30.0,
) -> np.ndarray | None:
    """Estimate uniform background from image border in Lab and segment foreground objects."""
    h, w = lab.shape[:2]
    lab_f = lab.astype(np.float32)
    margin_y = max(4, h // 20)
    margin_x = max(4, w // 20)
    y_limit = int(h * 0.85)  # Exclude potential bottom watermark/caption strip

    border_pixels = np.concatenate(
        [
            lab_f[:margin_y, :, :].reshape(-1, 3),
            lab_f[:y_limit, :margin_x, :].reshape(-1, 3),
            lab_f[:y_limit, -margin_x:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_std = np.std(border_pixels, axis=0)
    if float(bg_std[1]) > chroma_std_max or float(bg_std[2]) > chroma_std_max:
        return None

    bg_lab = np.median(border_pixels, axis=0)
    diff = lab_f - bg_lab
    chroma_dist = np.sqrt(diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)
    dist = np.sqrt(0.35 * diff[:, :, 0] ** 2 + 1.5 * diff[:, :, 1] ** 2 + 1.5 * diff[:, :, 2] ** 2)
    # Suppress cast shadows: darker than background with near-background chroma
    is_shadow = (diff[:, :, 0] < -10.0) & (chroma_dist < 18.0)
    return np.where(
        (dist > float(lab_dist_min)) & (lab_f[:, :, 0] > float(min_l)) & (~is_shadow),
        255,
        0,
    ).astype(np.uint8)


def fill_mask_holes(mask: np.ndarray, max_hole_ratio: float = 0.005) -> np.ndarray:
    """Fill only small internal holes (e.g., specular highlights), preserving gaps between touching fruits."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ph, pw = padded.shape[:2]
    ff_mask = np.zeros((ph + 2, pw + 2), dtype=np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(padded)[1:-1, 1:-1]

    max_hole_area = max(1, int(round(float(max_hole_ratio) * mask.size)))
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(holes)
    small_holes = np.zeros_like(mask, dtype=np.uint8)
    for idx in range(1, n_labels):
        if int(stats[idx, cv2.CC_STAT_AREA]) <= max_hole_area:
            small_holes[labels == idx] = 255
    return cv2.bitwise_or(mask, small_holes)


def apply_morphology(
    mask: np.ndarray,
    kernel_size: int = 5,
    open_iterations: int = 1,
    close_iterations: int = 2,
    fill_holes: bool = True,
    max_hole_ratio: float = 0.005,
) -> np.ndarray:
    """Clean binary mask with morphological opening, closing, and small-hole filling."""
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    cleaned = mask.copy()
    if open_iterations > 0:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=int(open_iterations))
    if close_iterations > 0:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=int(close_iterations))
    if fill_holes:
        cleaned = fill_mask_holes(cleaned, max_hole_ratio=max_hole_ratio)
    return cleaned


def run_grabcut_segmentation(
    bgr: np.ndarray,
    init_mask: np.ndarray | None = None,
    iterations: int = 4,
) -> np.ndarray:
    """Run classical GrabCut initialized from a trimap or center-inset rectangle."""
    h, w = bgr.shape[:2]
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    if init_mask is not None and np.count_nonzero(init_mask) > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        sure_fg = cv2.erode(init_mask, kernel, iterations=1)
        prob_fg = init_mask > 0
        gc_mask[prob_fg] = cv2.GC_PR_FGD
        gc_mask[sure_fg > 0] = cv2.GC_FGD
        # Border pixels are likely background
        border = max(2, min(h, w) // 40)
        gc_mask[:border, :] = cv2.GC_BGD
        gc_mask[-border:, :] = cv2.GC_BGD
        gc_mask[:, :border] = cv2.GC_BGD
        gc_mask[:, -border:] = cv2.GC_BGD
        mode = cv2.GC_INIT_WITH_MASK
        rect = (0, 0, 1, 1)
    else:
        margin_x = max(1, w // 15)
        margin_y = max(1, h // 15)
        rect = (margin_x, margin_y, max(1, w - 2 * margin_x), max(1, h - 2 * margin_y))
        mode = cv2.GC_INIT_WITH_RECT

    cv2.grabCut(bgr, gc_mask, rect, bgd_model, fgd_model, int(iterations), mode)
    out = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return out


def segment_foreground(pre: PreprocessedImage, config: dict[str, Any]) -> SegmentationResult:
    """Generate cleaned binary foreground mask using configured classical strategy."""
    seg_cfg = config.get("segmentation", {})
    method = str(seg_cfg.get("method", "hybrid")).lower()
    use_hsv = bool(seg_cfg.get("use_hsv", True))
    use_lab = bool(seg_cfg.get("use_lab", True))
    use_grabcut_fallback = bool(seg_cfg.get("use_grabcut_fallback", True))

    hsv_mask = build_hsv_mask(pre.hsv, seg_cfg.get("hsv_ranges", {})) if use_hsv else None
    lab_mask = build_lab_chroma_mask(pre.lab, float(seg_cfg.get("lab_chroma_min", 14))) if use_lab else None
    grabcut_mask: np.ndarray | None = None

    if method == "hsv" and hsv_mask is not None:
        raw_mask = hsv_mask
        method_used = "hsv"
    elif method == "lab" and lab_mask is not None:
        raw_mask = lab_mask
        method_used = "lab"
    elif method == "grabcut":
        init = hsv_mask if hsv_mask is not None else lab_mask
        grabcut_mask = run_grabcut_segmentation(
            pre.bgr, init_mask=init, iterations=int(seg_cfg.get("grabcut_iterations", 4))
        )
        raw_mask = grabcut_mask
        method_used = "grabcut"
    else:
        # Hybrid: intersect HSV color ranges with Lab chroma when both exist
        if hsv_mask is not None and lab_mask is not None:
            raw_mask = cv2.bitwise_and(hsv_mask, lab_mask)
            method_used = "hybrid_hsv_lab"
        elif hsv_mask is not None:
            raw_mask = hsv_mask
            method_used = "hsv"
        elif lab_mask is not None:
            raw_mask = lab_mask
            method_used = "lab"
        else:
            raw_mask = np.zeros(pre.bgr.shape[:2], dtype=np.uint8)
            method_used = "empty"

    cleaned = apply_morphology(
        raw_mask,
        kernel_size=int(seg_cfg.get("morphology_kernel_size", 5)),
        open_iterations=int(seg_cfg.get("open_iterations", 1)),
        close_iterations=int(seg_cfg.get("close_iterations", 1)),
        fill_holes=bool(seg_cfg.get("fill_holes", True)),
        max_hole_ratio=float(seg_cfg.get("max_hole_ratio", 0.005)),
    )

    crevice_v_min = int(seg_cfg.get("crevice_v_min", 70))
    if crevice_v_min > 0:
        cleaned[pre.hsv[:, :, 2] < crevice_v_min] = 0

    fg_ratio = np.count_nonzero(cleaned) / float(cleaned.size)
    min_ratio = float(config.get("regions", {}).get("min_area_ratio", 0.002))

    # If color mask captured >65% of frame, check if border is a uniform colored background (e.g., wood/yellow)
    if fg_ratio > 0.65 and bool(seg_cfg.get("use_border_bg_fallback", True)):
        bg_sub_mask = build_border_background_mask(
            pre.lab,
            chroma_std_max=float(seg_cfg.get("border_chroma_std_max", 10.0)),
            lab_dist_min=float(seg_cfg.get("border_lab_dist_min", 28.0)),
        )
        if bg_sub_mask is not None:
            cleaned = apply_morphology(
                bg_sub_mask,
                kernel_size=int(seg_cfg.get("morphology_kernel_size", 5)),
                open_iterations=2,
                close_iterations=2,
                fill_holes=bool(seg_cfg.get("fill_holes", True)),
                max_hole_ratio=float(seg_cfg.get("max_hole_ratio", 0.005)),
            )
            fg_ratio = np.count_nonzero(cleaned) / float(cleaned.size)
            method_used = f"{method_used}+border_bg"

    if use_grabcut_fallback and method != "grabcut" and fg_ratio < min_ratio:
        grabcut_mask = run_grabcut_segmentation(
            pre.bgr, init_mask=None,
            iterations=int(seg_cfg.get("grabcut_iterations", 4)),
        )
        cleaned = apply_morphology(
            grabcut_mask,
            kernel_size=int(seg_cfg.get("morphology_kernel_size", 5)),
            open_iterations=int(seg_cfg.get("open_iterations", 1)),
            close_iterations=int(seg_cfg.get("close_iterations", 1)),
            fill_holes=bool(seg_cfg.get("fill_holes", True)),
            max_hole_ratio=float(seg_cfg.get("max_hole_ratio", 0.005)),
        )
        method_used = f"{method_used}+grabcut_fallback"

    return SegmentationResult(
        mask=cleaned,
        hsv_mask=hsv_mask,
        lab_mask=lab_mask,
        grabcut_mask=grabcut_mask,
        method_used=method_used,
    )
