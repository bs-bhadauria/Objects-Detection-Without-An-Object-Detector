"""Classical image preprocessing: resizing, color spaces, denoising, and optional CLAHE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessedImage:
    """Container for original and preprocessed color representations."""

    original_bgr: np.ndarray
    bgr: np.ndarray
    hsv: np.ndarray
    lab: np.ndarray
    gray: np.ndarray
    scale_x: float
    scale_y: float


def resize_preserving_aspect(
    image: np.ndarray,
    max_dimension: int | None,
) -> tuple[np.ndarray, float, float]:
    """Resize image so longest side <= max_dimension; return (resized, scale_x, scale_y)."""
    h, w = image.shape[:2]
    if max_dimension is None or max_dimension <= 0 or max(h, w) <= max_dimension:
        return image.copy(), 1.0, 1.0

    scale = max_dimension / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, new_w / float(w), new_h / float(h)


def apply_clahe_lab(lab: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """Apply CLAHE on the L channel of a Lab image to normalize uneven illumination."""
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_size, tile_size))
    l_eq = clahe.apply(l_ch)
    return cv2.merge([l_eq, a_ch, b_ch])


def preprocess_image(image_bgr: np.ndarray, config: dict[str, Any]) -> PreprocessedImage:
    """Run deterministic classical preprocessing on a BGR image."""
    max_dim = config.get("input", {}).get("max_dimension")
    proc_cfg = config.get("preprocessing", {})

    resized_bgr, scale_x, scale_y = resize_preserving_aspect(image_bgr, max_dim)

    ksize = int(proc_cfg.get("blur_kernel_size", 5))
    if ksize > 1:
        if ksize % 2 == 0:
            ksize += 1
        denoised_bgr = cv2.GaussianBlur(resized_bgr, (ksize, ksize), 0)
    else:
        denoised_bgr = resized_bgr

    lab = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2Lab)
    if proc_cfg.get("apply_clahe", False):
        clip_limit = float(proc_cfg.get("clahe_clip_limit", 2.0))
        tile_size = int(proc_cfg.get("clahe_tile_grid_size", 8))
        lab = apply_clahe_lab(lab, clip_limit=clip_limit, tile_size=tile_size)
        working_bgr = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
    else:
        working_bgr = denoised_bgr

    hsv = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2GRAY)

    return PreprocessedImage(
        original_bgr=image_bgr,
        bgr=working_bgr,
        hsv=hsv,
        lab=lab,
        gray=gray,
        scale_x=scale_x,
        scale_y=scale_y,
    )
