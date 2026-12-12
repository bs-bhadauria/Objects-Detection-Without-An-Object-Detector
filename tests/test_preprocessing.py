"""Unit tests for image I/O and preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from src.io_utils import load_config, load_image, save_image
from src.preprocessing import preprocess_image, resize_preserving_aspect


def test_load_image_invalid_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.jpg")


def test_load_image_corrupt_file(tmp_path):
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not-an-image")
    with pytest.raises(ValueError):
        load_image(bad)


def test_resize_preserving_aspect():
    img = np.zeros((600, 1200, 3), dtype=np.uint8)
    resized, sx, sy = resize_preserving_aspect(img, max_dimension=600)
    assert resized.shape == (300, 600, 3)
    assert pytest.approx(sx, rel=1e-3) == 0.5
    assert pytest.approx(sy, rel=1e-3) == 0.5


def test_preprocess_image_outputs(tmp_path):
    img = np.full((120, 160, 3), 128, dtype=np.uint8)
    p = tmp_path / "sample.png"
    save_image(img, p)
    loaded = load_image(p)
    cfg = load_config("configs/default.yaml")
    cfg["preprocessing"]["apply_clahe"] = True
    pre = preprocess_image(loaded, cfg)
    assert pre.hsv.shape == loaded.shape
    assert pre.lab.shape == loaded.shape
    assert pre.gray.shape == (120, 160)
