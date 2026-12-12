"""Unit tests for handcrafted descriptor extraction and reference database persistence."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.descriptor_database import (
    build_reference_database,
    load_reference_database,
    save_reference_database,
)
from src.feature_extraction import extract_region_features
from src.io_utils import load_config, save_image
from src.preprocessing import preprocess_image
from src.shape_features import ShapeMetrics


def test_descriptor_dimensions_and_normalization():
    cfg = load_config("configs/default.yaml")
    bgr = np.full((100, 100, 3), 240, dtype=np.uint8)
    cv2.circle(bgr, (50, 50), 35, (20, 20, 210), -1)
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 35, 255, -1)
    pre = preprocess_image(bgr, cfg)
    shape = ShapeMetrics(3848.0, 220.0, 0.99, 1.0, 0.99, 0.78, 70.0, False, (15, 15, 85, 85))

    feats = extract_region_features(pre.hsv, pre.lab, pre.gray, mask, shape, cfg)
    assert feats.valid
    assert feats.is_finite()
    assert pytest.approx(float(feats.color_hist.sum()), abs=1e-4) == 1.0
    assert pytest.approx(float(feats.lbp_hist.sum()), abs=1e-4) == 1.0
    assert pytest.approx(float(np.linalg.norm(feats.hog_vec)), abs=1e-4) == 1.0


def test_reference_database_build_save_load(tmp_path):
    ref_dir = tmp_path / "refs"
    (ref_dir / "apple").mkdir(parents=True)
    (ref_dir / "orange").mkdir(parents=True)

    apple = np.full((120, 120, 3), 245, dtype=np.uint8)
    cv2.circle(apple, (60, 60), 40, (25, 25, 205), -1)
    save_image(apple, ref_dir / "apple" / "apple_01.png")

    orange = np.full((120, 120, 3), 245, dtype=np.uint8)
    cv2.circle(orange, (60, 60), 40, (0, 140, 255), -1)
    save_image(orange, ref_dir / "orange" / "orange_01.png")

    cfg = load_config("configs/default.yaml")
    db = build_reference_database(cfg, references_dir=ref_dir)
    assert db.classes() == ["apple", "orange"]
    assert len(db.entries) == 2

    npz_path, meta_path = save_reference_database(
        db, tmp_path / "db.npz", tmp_path / "meta.json"
    )
    loaded = load_reference_database(npz_path, meta_path, expected_config=cfg)
    assert len(loaded.entries) == 2
    assert loaded.config_hash == db.config_hash
