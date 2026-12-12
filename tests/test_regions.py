"""Unit tests for shape features, region filtering, and watershed instance separation."""

from __future__ import annotations

import cv2
import numpy as np

from src.io_utils import load_config
from src.preprocessing import preprocess_image
from src.region_proposals import filter_and_propose_regions
from src.shape_features import compute_contour_shape
from src.watershed import separate_touching_instances


def test_circularity_zero_perimeter_guard():
    single_pt = np.array([[[10, 10]]], dtype=np.int32)
    shape = compute_contour_shape(single_pt, (100, 100))
    assert shape.circularity == 0.0
    assert shape.area == 0.0


def test_circularity_of_disk():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 50, 255, -1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shape = compute_contour_shape(contours[0], mask.shape)
    assert 0.80 <= shape.circularity <= 1.05
    assert shape.solidity > 0.95
    assert not shape.border_touching


def test_watershed_separates_two_touching_circles():
    img = np.full((240, 320, 3), 240, dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=np.uint8)
    cv2.circle(img, (115, 120), 45, (20, 20, 210), -1)
    cv2.circle(img, (195, 120), 45, (0, 140, 255), -1)
    cv2.circle(mask, (115, 120), 45, 255, -1)
    cv2.circle(mask, (195, 120), 45, 255, -1)

    cfg = load_config("configs/default.yaml")
    ws = separate_touching_instances(img, mask, cfg)
    assert ws.split_applied is True
    assert len(ws.instance_masks) == 2
    for m in ws.instance_masks:
        assert m.shape == mask.shape

    pre = preprocess_image(img, cfg)
    cands = filter_and_propose_regions(pre, ws.instance_masks, cfg)
    assert len(cands) == 2
