"""End-to-end integration test and prohibited-package audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from src.descriptor_database import build_reference_database, save_reference_database
from src.evaluation import evaluate_prediction
from src.io_utils import load_config, save_image, save_json
from src.pipeline import run_pipeline

PROHIBITED_MODULES = {
    "torch",
    "torchvision",
    "tensorflow",
    "ultralytics",
    "transformers",
    "timm",
    "detectron2",
    "mmdet",
}


def _draw_textured_fruit(canvas: np.ndarray, center: tuple[int, int], radius: int, bgr: tuple[int, int, int], noise_amp: int) -> None:
    cv2.circle(canvas, center, radius, bgr, -1)
    if noise_amp > 0:
        rng = np.random.default_rng(42)
        h, w = canvas.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        mask = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius**2
        jitter = rng.integers(-noise_amp, noise_amp + 1, size=(h, w, 3), dtype=np.int16)
        updated = np.clip(canvas.astype(np.int16) + jitter, 0, 255).astype(np.uint8)
        canvas[mask] = updated[mask]


def test_end_to_end_pipeline_and_no_prohibited_imports(tmp_path):
    # 1. Build synthetic references (apple=red smooth, orange=orange textured)
    ref_dir = tmp_path / "references"
    (ref_dir / "apple").mkdir(parents=True)
    (ref_dir / "orange").mkdir(parents=True)

    for idx in range(2):
        a = np.full((140, 140, 3), 245, dtype=np.uint8)
        _draw_textured_fruit(a, (70, 70), 48, (25, 25, 205), noise_amp=4)
        save_image(a, ref_dir / "apple" / f"apple_{idx}.png")

        o = np.full((140, 140, 3), 245, dtype=np.uint8)
        _draw_textured_fruit(o, (70, 70), 48, (0, 140, 255), noise_amp=18)
        save_image(o, ref_dir / "orange" / f"orange_{idx}.png")

    # 2. Build synthetic controlled scene with 4 apples and 4 oranges (including 2 touching)
    scene = np.full((480, 720, 3), 245, dtype=np.uint8)
    gt_instances = []
    apple_centers = [(100, 120), (240, 120), (380, 120), (540, 120)]
    orange_centers = [(100, 320), (240, 320), (420, 320), (496, 320)]  # last 2 touching (r=42)

    for cx, cy in apple_centers:
        _draw_textured_fruit(scene, (cx, cy), 42, (25, 25, 205), noise_amp=4)
        gt_instances.append({"label": "apple", "bbox": [cx - 42, cy - 42, cx + 42, cy + 42]})
    for cx, cy in orange_centers:
        _draw_textured_fruit(scene, (cx, cy), 42, (0, 140, 255), noise_amp=18)
        gt_instances.append({"label": "orange", "bbox": [cx - 42, cy - 42, cx + 42, cy + 42]})

    scene_path = tmp_path / "controlled_scene.png"
    save_image(scene, scene_path)
    gt_path = save_json({"instances": gt_instances}, tmp_path / "gt.json")

    cfg = load_config("configs/default.yaml")
    cfg["output"]["output_dir"] = str(tmp_path / "outputs")
    cfg["database"]["db_path"] = str(tmp_path / "ref_db.npz")
    cfg["database"]["meta_path"] = str(tmp_path / "ref_db_meta.json")

    db = build_reference_database(cfg, references_dir=ref_dir)
    save_reference_database(db, cfg["database"]["db_path"], cfg["database"]["meta_path"])

    result = run_pipeline(scene_path, cfg, db=db, save_outputs=True)

    assert result["counts"]["apple"] == 4
    assert result["counts"]["orange"] == 4
    assert result["counts"]["total_accepted"] == 8
    assert Path(result["saved_paths"]["annotated"]).exists()
    assert Path(result["saved_paths"]["json"]).exists()
    assert Path(result["saved_paths"]["csv"]).exists()

    # Check JSON serializable & valid bounds
    json.dumps(result)
    for inst in result["instances"]:
        x1, y1, x2, y2 = inst["bbox"]
        assert 0 <= x1 < x2 <= 720
        assert 0 <= y1 < y2 <= 480
        assert inst["label"] in {"apple", "orange", "unknown"}

    eval_metrics = evaluate_prediction(result, gt_path, iou_threshold=0.50)
    assert eval_metrics["count_error"]["total_abs_err"] == 0
    assert eval_metrics["correct_labels"] == 8

    # Constraint audit: ensure no prohibited deep-learning packages were imported
    loaded_prohibited = PROHIBITED_MODULES.intersection(sys.modules.keys())
    assert not loaded_prohibited, f"Prohibited modules imported: {loaded_prohibited}"
