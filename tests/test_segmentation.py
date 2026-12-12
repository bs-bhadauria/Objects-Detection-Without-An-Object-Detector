"""Unit tests for classical segmentation, HSV red wrap-around, and morphology."""

from __future__ import annotations

import cv2
import numpy as np

from src.io_utils import load_config
from src.preprocessing import preprocess_image
from src.segmentation import apply_morphology, build_hsv_mask, segment_foreground


def test_hsv_red_hue_wraparound():
    # Create an HSV image with H=3 (low red) and H=174 (high red)
    hsv = np.zeros((40, 80, 3), dtype=np.uint8)
    hsv[:, :40] = (3, 200, 200)
    hsv[:, 40:] = (174, 200, 200)
    cfg = load_config("configs/default.yaml")
    mask = build_hsv_mask(hsv, cfg["segmentation"]["hsv_ranges"])
    assert np.all(mask[:, :40] == 255)
    assert np.all(mask[:, 40:] == 255)


def test_morphology_removes_single_pixel_speckles():
    mask = np.zeros((60, 60), dtype=np.uint8)
    cv2.circle(mask, (30, 30), 15, 255, -1)
    mask[5, 5] = 255  # isolated speckle
    cleaned = apply_morphology(mask, kernel_size=5, open_iterations=1, close_iterations=1)
    assert cleaned[5, 5] == 0
    assert cleaned[30, 30] == 255


def test_segment_foreground_on_synthetic_fruits():
    img = np.full((240, 320, 3), 240, dtype=np.uint8)  # white background
    cv2.circle(img, (90, 120), 40, (20, 20, 210), -1)   # BGR red circle
    cv2.circle(img, (220, 120), 40, (0, 140, 255), -1)  # BGR orange circle
    cfg = load_config("configs/default.yaml")
    pre = preprocess_image(img, cfg)
    seg = segment_foreground(pre, cfg)
    assert seg.mask[120, 90] == 255
    assert seg.mask[120, 220] == 255
    assert seg.mask[10, 10] == 0
