"""Geometric and shape descriptor calculations for contours and binary masks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ShapeMetrics:
    """Geometric properties of a candidate contour."""

    area: float
    perimeter: float
    circularity: float
    aspect_ratio: float
    solidity: float
    extent: float
    equivalent_diameter: float
    border_touching: bool
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)

    def to_vector(self) -> np.ndarray:
        """Return bounded, scale-invariant shape feature vector."""
        ar_norm = min(self.aspect_ratio, 3.0) / 3.0
        return np.array(
            [
                float(np.clip(self.circularity, 0.0, 1.0)),
                float(np.clip(self.solidity, 0.0, 1.0)),
                float(np.clip(self.extent, 0.0, 1.0)),
                float(ar_norm),
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, float | bool | list[int]]:
        """Serialize shape metrics to JSON-friendly dict."""
        return {
            "area": round(self.area, 2),
            "perimeter": round(self.perimeter, 2),
            "circularity": round(self.circularity, 4),
            "aspect_ratio": round(self.aspect_ratio, 4),
            "solidity": round(self.solidity, 4),
            "extent": round(self.extent, 4),
            "equivalent_diameter": round(self.equivalent_diameter, 2),
            "border_touching": self.border_touching,
            "bbox": list(self.bbox),
        }


def compute_contour_shape(contour: np.ndarray, image_shape: tuple[int, int]) -> ShapeMetrics:
    """Compute geometric descriptors for a single OpenCV contour."""
    img_h, img_w = image_shape[:2]
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    circularity = (4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 0.0 else 0.0

    x, y, w, h = cv2.boundingRect(contour)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + w), min(img_h, y + h)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    aspect_ratio = bw / float(bh)
    bbox_area = float(bw * bh)
    extent = area / bbox_area if bbox_area > 0.0 else 0.0

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0.0 else 0.0

    equiv_diameter = float(np.sqrt(4.0 * area / np.pi)) if area > 0.0 else 0.0
    border_touching = (x1 <= 1) or (y1 <= 1) or (x2 >= img_w - 1) or (y2 >= img_h - 1)

    return ShapeMetrics(
        area=area,
        perimeter=perimeter,
        circularity=float(circularity),
        aspect_ratio=float(aspect_ratio),
        solidity=float(solidity),
        extent=float(extent),
        equivalent_diameter=equiv_diameter,
        border_touching=border_touching,
        bbox=(x1, y1, x2, y2),
    )


def compute_mask_shape(mask: np.ndarray) -> ShapeMetrics | None:
    """Compute shape metrics from the largest external contour of a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    return compute_contour_shape(largest, mask.shape[:2])
