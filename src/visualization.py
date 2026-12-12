"""Visualization helpers for annotated outputs, candidate contours, and watershed debug maps."""

from __future__ import annotations

import cv2
import numpy as np

from src.classification import ClassifiedInstance
from src.region_proposals import CandidateRegion

CLASS_COLORS = {
    "apple": (40, 40, 230),     # BGR Red
    "orange": (0, 145, 255),    # BGR Orange
    "unknown": (180, 180, 180), # BGR Gray
}


def clip_bbox(bbox: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    """Clip bounding box [x1, y1, x2, y2] to valid image bounds."""
    x1 = max(0, min(int(bbox[0]), width - 1))
    y1 = max(0, min(int(bbox[1]), height - 1))
    x2 = max(x1 + 1, min(int(bbox[2]), width))
    y2 = max(y1 + 1, min(int(bbox[3]), height))
    return (x1, y1, x2, y2)


def draw_annotated_instances(
    image_bgr: np.ndarray,
    instances: list[ClassifiedInstance],
    counts: dict[str, int],
) -> np.ndarray:
    """Draw instance bounding boxes, labels, similarity scores, and summary counts."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, min(h, w) // 300)
    font_scale = max(0.5, min(h, w) / 1100.0)

    for inst in instances:
        x1, y1, x2, y2 = clip_bbox(inst.bbox, w, h)
        color = CLASS_COLORS.get(inst.label, (255, 255, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        tag = f"{inst.label} #{inst.instance_id} sim={inst.similarity:.2f}"
        if inst.status == "partial":
            tag += " (partial)"
        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        label_y = max(th + 6, y1 - 4)
        cv2.rectangle(
            canvas,
            (x1, label_y - th - baseline - 4),
            (min(w, x1 + tw + 8), label_y + 2),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            tag,
            (x1 + 4, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    banner = (
        f"Apples: {counts.get('apple', 0)} | "
        f"Oranges: {counts.get('orange', 0)} | "
        f"Unknown: {counts.get('unknown', 0)} | "
        f"Total Accepted: {counts.get('total_accepted', 0)}"
    )
    cv2.rectangle(canvas, (0, 0), (w, 36), (25, 25, 25), -1)
    cv2.putText(
        canvas,
        banner,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def draw_candidate_regions(image_bgr: np.ndarray, candidates: list[CandidateRegion]) -> np.ndarray:
    """Draw candidate bounding boxes and contours for localization debugging."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    for cand in candidates:
        x1, y1, x2, y2 = clip_bbox(cand.bbox, w, h)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            canvas,
            f"cand #{cand.region_id}",
            (x1 + 2, max(16, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def render_distance_heatmap(dist_map: np.ndarray) -> np.ndarray:
    """Normalize float distance transform into a colorized debug image."""
    norm = cv2.normalize(dist_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET)
