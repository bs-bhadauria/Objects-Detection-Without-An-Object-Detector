"""Unit tests for similarity bounds, unknown rejection, and duplicate suppression."""

from __future__ import annotations

import numpy as np

from src.classification import (
    ClassifiedInstance,
    classify_candidate,
    suppress_duplicate_instances,
)
from src.descriptor_database import ReferenceDatabase, ReferenceEntry
from src.feature_extraction import HandcraftedFeatures
from src.io_utils import load_config
from src.region_proposals import CandidateRegion
from src.shape_features import ShapeMetrics
from src.similarity import compute_pairwise_similarity


def _make_dummy_candidate(region_id: int = 1, bbox=(10, 10, 50, 50)) -> CandidateRegion:
    crop = np.zeros((40, 40, 3), dtype=np.uint8)
    gray = np.zeros((40, 40), dtype=np.uint8)
    mask = np.full((40, 40), 255, dtype=np.uint8)
    shape = ShapeMetrics(1600.0, 160.0, 0.78, 1.0, 1.0, 1.0, 45.0, False, bbox)
    return CandidateRegion(region_id, bbox, crop, crop, crop, gray, mask, shape, False, 1.0)


def test_similarity_bounds_and_identical_ordering():
    cfg = load_config("configs/default.yaml")
    f1 = HandcraftedFeatures(
        color_hist=np.array([0.8, 0.2, 0.0], dtype=np.float32),
        hog_vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        lbp_hist=np.array([0.7, 0.3], dtype=np.float32),
        shape_vec=np.array([0.9, 0.95, 0.8, 0.33], dtype=np.float32),
    )
    f2 = HandcraftedFeatures(
        color_hist=np.array([0.0, 0.1, 0.9], dtype=np.float32),
        hog_vec=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        lbp_hist=np.array([0.1, 0.9], dtype=np.float32),
        shape_vec=np.array([0.3, 0.5, 0.4, 0.9], dtype=np.float32),
    )
    same = compute_pairwise_similarity(f1, f1, cfg)
    diff = compute_pairwise_similarity(f1, f2, cfg)
    assert 0.99 <= same.total <= 1.0
    assert 0.0 <= diff.total < same.total


def test_unknown_rejection_when_below_threshold():
    cfg = load_config("configs/default.yaml")
    cfg["matching"]["minimum_similarity"] = 0.95
    f_ref = HandcraftedFeatures(
        color_hist=np.array([1.0, 0.0], dtype=np.float32),
        hog_vec=np.array([1.0, 0.0], dtype=np.float32),
        lbp_hist=np.array([1.0, 0.0], dtype=np.float32),
        shape_vec=np.array([0.9, 0.9, 0.8, 0.33], dtype=np.float32),
    )
    f_cand = HandcraftedFeatures(
        color_hist=np.array([0.0, 1.0], dtype=np.float32),
        hog_vec=np.array([0.0, 1.0], dtype=np.float32),
        lbp_hist=np.array([0.0, 1.0], dtype=np.float32),
        shape_vec=np.array([0.2, 0.3, 0.4, 0.9], dtype=np.float32),
    )
    db = ReferenceDatabase(
        entries=[ReferenceEntry("a1", "apple", "a.png", f_ref, {})],
        schema_version="1.0.0",
        config_hash="abc",
        feature_config={},
    )
    res = classify_candidate(_make_dummy_candidate(), f_cand, db, cfg)
    assert res.label == "unknown"
    assert res.status == "rejected_unknown"


def test_suppress_duplicates_preserves_touching_fruits():
    a = ClassifiedInstance(1, "apple", (10, 10, 110, 110), 0.90, {}, None, "accepted")
    a_dup = ClassifiedInstance(2, "apple", (12, 12, 110, 110), 0.70, {}, None, "accepted")
    b_touch = ClassifiedInstance(3, "orange", (100, 10, 200, 110), 0.85, {}, None, "accepted")
    kept = suppress_duplicate_instances([a, a_dup, b_touch], iou_threshold=0.85)
    assert len(kept) == 2
    assert {k.label for k in kept} == {"apple", "orange"}
