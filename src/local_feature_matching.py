"""Comparative experiment: ORB (and optional SIFT) keypoint matching with RANSAC verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.io_utils import load_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class LocalFeatureMatchResult:
    """Summary of local keypoint matching between one reference crop and target image."""

    label: str
    template_name: str
    method: str
    ref_keypoints: int
    target_keypoints: int
    good_matches: int
    inliers: int
    localized_bbox: tuple[int, int, int, int] | None


def _match_with_detector(
    detector: Any,
    norm_type: int,
    method_name: str,
    ref_gray: np.ndarray,
    target_gray: np.ndarray,
    label: str,
    template_name: str,
    ratio_thresh: float,
    min_good_matches: int,
) -> LocalFeatureMatchResult:
    kp_ref, des_ref = detector.detectAndCompute(ref_gray, None)
    kp_tgt, des_tgt = detector.detectAndCompute(target_gray, None)

    n_ref = len(kp_ref) if kp_ref is not None else 0
    n_tgt = len(kp_tgt) if kp_tgt is not None else 0

    if des_ref is None or des_tgt is None or len(des_ref) < 2 or len(des_tgt) < 2:
        return LocalFeatureMatchResult(
            label=label,
            template_name=template_name,
            method=method_name,
            ref_keypoints=n_ref,
            target_keypoints=n_tgt,
            good_matches=0,
            inliers=0,
            localized_bbox=None,
        )

    matcher = cv2.BFMatcher(norm_type)
    knn_matches = matcher.knnMatch(des_ref, des_tgt, k=2)
    good = []
    for pair in knn_matches:
        if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
            good.append(pair[0])

    inliers = 0
    bbox: tuple[int, int, int, int] | None = None
    if len(good) >= max(4, min_good_matches):
        src_pts = np.float32([kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_tgt[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if homography is not None and mask is not None:
            inliers = int(mask.sum())
            if inliers >= 4:
                rh, rw = ref_gray.shape[:2]
                corners = np.float32([[0, 0], [0, rh - 1], [rw - 1, rh - 1], [rw - 1, 0]]).reshape(
                    -1, 1, 2
                )
                proj = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
                th, tw = target_gray.shape[:2]
                x1 = int(np.clip(np.min(proj[:, 0]), 0, tw - 1))
                y1 = int(np.clip(np.min(proj[:, 1]), 0, th - 1))
                x2 = int(np.clip(np.max(proj[:, 0]), 0, tw - 1))
                y2 = int(np.clip(np.max(proj[:, 1]), 0, th - 1))
                if x2 > x1 and y2 > y1:
                    bbox = (x1, y1, x2, y2)

    return LocalFeatureMatchResult(
        label=label,
        template_name=template_name,
        method=method_name,
        ref_keypoints=n_ref,
        target_keypoints=n_tgt,
        good_matches=len(good),
        inliers=inliers,
        localized_bbox=bbox,
    )


def run_local_feature_comparison(
    target_bgr: np.ndarray,
    references_dir: str | Path,
    config: dict[str, Any],
    use_sift: bool = True,
) -> list[LocalFeatureMatchResult]:
    """Run ORB (and SIFT if available) matching across reference crops."""
    comp_cfg = config.get("comparison", {})
    n_features = int(comp_cfg.get("orb_n_features", 500))
    ratio_thresh = float(comp_cfg.get("orb_ratio_test", 0.75))
    min_good = int(comp_cfg.get("min_good_matches", 8))

    target_gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=n_features)
    sift = cv2.SIFT_create() if (use_sift and hasattr(cv2, "SIFT_create")) else None

    results: list[LocalFeatureMatchResult] = []
    ref_root = Path(references_dir)
    for class_dir in sorted(p for p in ref_root.iterdir() if p.is_dir()):
        label = class_dir.name.lower()
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS or img_path.stem.endswith("_mask"):
                continue
            ref_gray = cv2.cvtColor(load_image(img_path), cv2.COLOR_BGR2GRAY)
            results.append(
                _match_with_detector(
                    orb, cv2.NORM_HAMMING, "ORB", ref_gray, target_gray,
                    label, img_path.name, ratio_thresh, min_good,
                )
            )
            if sift is not None:
                results.append(
                    _match_with_detector(
                        sift, cv2.NORM_L2, "SIFT", ref_gray, target_gray,
                        label, img_path.name, ratio_thresh, min_good,
                    )
                )
    return results
