"""Comparative experiment: multi-scale classical template matching with NMS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.classification import compute_box_iou
from src.io_utils import load_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class TemplateDetection:
    """Single detection from multi-scale template matching."""

    label: str
    bbox: tuple[int, int, int, int]
    score: float
    scale: float
    template_name: str


def nms_detections(
    detections: list[TemplateDetection], iou_threshold: float = 0.40
) -> list[TemplateDetection]:
    """Apply greedy Non-Maximum Suppression across overlapping template windows."""
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: list[TemplateDetection] = []
    for det in ordered:
        if not any(compute_box_iou(det.bbox, k.bbox) >= iou_threshold for k in kept):
            kept.append(det)
    return kept


def run_multiscale_template_matching(
    target_bgr: np.ndarray,
    references_dir: str | Path,
    config: dict[str, Any],
) -> list[TemplateDetection]:
    """Run multi-scale cv2.matchTemplate across apple and orange reference crops."""
    comp_cfg = config.get("comparison", {})
    scales = [float(s) for s in comp_cfg.get("template_scales", [0.6, 0.8, 1.0, 1.2, 1.4])]
    threshold = float(comp_cfg.get("template_threshold", 0.55))
    nms_iou = float(comp_cfg.get("template_nms_iou", 0.40))

    target_h, target_w = target_bgr.shape[:2]
    ref_root = Path(references_dir)
    raw_detections: list[TemplateDetection] = []

    for class_dir in sorted(p for p in ref_root.iterdir() if p.is_dir()):
        label = class_dir.name.lower()
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS or img_path.stem.endswith("_mask"):
                continue
            tmpl = load_image(img_path)
            th, tw = tmpl.shape[:2]

            for scale in scales:
                sw = max(8, int(round(tw * scale)))
                sh = max(8, int(round(th * scale)))
                if sw >= target_w or sh >= target_h:
                    continue
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                scaled_tmpl = cv2.resize(tmpl, (sw, sh), interpolation=interp)

                res = cv2.matchTemplate(target_bgr, scaled_tmpl, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= threshold)
                for y, x in zip(ys.tolist(), xs.tolist()):
                    score = float(res[y, x])
                    raw_detections.append(
                        TemplateDetection(
                            label=label,
                            bbox=(x, y, x + sw, y + sh),
                            score=score,
                            scale=scale,
                            template_name=img_path.name,
                        )
                    )

    return nms_detections(raw_detections, iou_threshold=nms_iou)
