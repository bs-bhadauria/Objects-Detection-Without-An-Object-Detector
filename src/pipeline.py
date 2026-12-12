"""End-to-end classical CV pipeline orchestration and artifact persistence."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from src.classification import (
    ClassifiedInstance,
    classify_candidate,
    suppress_duplicate_instances,
)
from src.descriptor_database import ReferenceDatabase, load_reference_database
from src.feature_extraction import extract_region_features
from src.io_utils import load_image, save_image, save_instances_csv, save_json
from src.preprocessing import preprocess_image
from src.region_proposals import filter_and_propose_regions
from src.segmentation import segment_foreground
from src.visualization import (
    clip_bbox,
    draw_annotated_instances,
    draw_candidate_regions,
    render_distance_heatmap,
)
from src.watershed import separate_touching_instances


def _scale_bbox_to_original(
    bbox: tuple[int, int, int, int],
    scale_x: float,
    scale_y: float,
    orig_w: int,
    orig_h: int,
) -> tuple[int, int, int, int]:
    """Map bounding box from preprocessed space back to original image dimensions."""
    x1 = int(round(bbox[0] / scale_x))
    y1 = int(round(bbox[1] / scale_y))
    x2 = int(round(bbox[2] / scale_x))
    y2 = int(round(bbox[3] / scale_y))
    return clip_bbox((x1, y1, x2, y2), orig_w, orig_h)


def run_pipeline(
    image_path: str | Path,
    config: dict[str, Any],
    db: ReferenceDatabase | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute full classical CV pipeline on a single image and return structured results."""
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    if db is None:
        db_cfg = config.get("database", {})
        db = load_reference_database(
            db_path=db_cfg.get("db_path", "outputs/reference_db.npz"),
            meta_path=db_cfg.get("meta_path", "outputs/reference_db_meta.json"),
            expected_config=config,
        )

    raw_bgr = load_image(image_path)
    orig_h, orig_w = raw_bgr.shape[:2]

    # 1. Preprocessing
    t0 = time.perf_counter()
    pre = preprocess_image(raw_bgr, config)
    timings["preprocessing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Segmentation
    t0 = time.perf_counter()
    seg = segment_foreground(pre, config)
    timings["segmentation_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 3. Watershed instance separation
    t0 = time.perf_counter()
    ws = separate_touching_instances(pre.bgr, seg.mask, config)
    timings["watershed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 4. Candidate proposals
    t0 = time.perf_counter()
    candidates = filter_and_propose_regions(pre, ws.instance_masks, config)
    timings["region_proposals_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 5. Feature extraction & classification
    t0 = time.perf_counter()
    classified: list[ClassifiedInstance] = []
    for cand in candidates:
        feats = extract_region_features(
            cand.crop_hsv, cand.crop_lab, cand.crop_gray, cand.crop_mask, cand.shape, config
        )
        inst = classify_candidate(cand, feats, db, config)
        inst.bbox = _scale_bbox_to_original(
            inst.bbox, pre.scale_x, pre.scale_y, orig_w, orig_h
        )
        classified.append(inst)

    dup_iou = float(config.get("regions", {}).get("duplicate_iou_threshold", 0.85))
    final_instances = suppress_duplicate_instances(classified, iou_threshold=dup_iou)
    timings["feature_matching_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    apple_count = sum(1 for i in final_instances if i.label == "apple")
    orange_count = sum(1 for i in final_instances if i.label == "orange")
    unknown_count = sum(1 for i in final_instances if i.label == "unknown")
    counts = {
        "apple": apple_count,
        "orange": orange_count,
        "unknown": unknown_count,
        "total_accepted": apple_count + orange_count,
        "total_regions": len(final_instances),
    }

    annotated_bgr = draw_annotated_instances(raw_bgr, final_instances, counts)
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    timings["total_ms"] = total_ms

    stem = Path(image_path).stem
    out_cfg = config.get("output", {})
    out_dir = Path(out_cfg.get("output_dir", "outputs"))
    saved_paths: dict[str, str] = {}

    if save_outputs:
        if out_cfg.get("save_annotated", True):
            p = save_image(annotated_bgr, out_dir / "annotated" / f"{stem}_annotated.png")
            saved_paths["annotated"] = str(p)
        if out_cfg.get("save_masks", True):
            p = save_image(seg.mask, out_dir / "masks" / f"{stem}_fg_mask.png")
            saved_paths["fg_mask"] = str(p)
            if seg.hsv_mask is not None:
                save_image(seg.hsv_mask, out_dir / "masks" / f"{stem}_hsv_mask.png")
            if seg.lab_mask is not None:
                save_image(seg.lab_mask, out_dir / "masks" / f"{stem}_lab_mask.png")
            if seg.grabcut_mask is not None:
                save_image(seg.grabcut_mask, out_dir / "masks" / f"{stem}_grabcut_mask.png")
        if out_cfg.get("save_debug", True):
            save_image(pre.bgr, out_dir / "debug" / f"{stem}_preprocessed.png")
            save_image(
                draw_candidate_regions(pre.bgr, candidates),
                out_dir / "debug" / f"{stem}_candidates.png",
            )
            save_image(
                render_distance_heatmap(ws.distance_map),
                out_dir / "debug" / f"{stem}_distance_map.png",
            )
            save_image(
                ws.boundary_overlay,
                out_dir / "debug" / f"{stem}_watershed_boundaries.png",
            )

    result_payload = {
        "image": str(image_path),
        "segmentation_method": seg.method_used,
        "watershed_split_applied": ws.split_applied,
        "counts": counts,
        "instances": [
            {
                "id": inst.instance_id,
                "label": inst.label,
                "bbox": list(inst.bbox),
                "similarity": round(float(inst.similarity), 4),
                "status": inst.status,
                "class_scores": {k: round(float(v), 4) for k, v in inst.class_scores.items()},
                "breakdown": inst.breakdown.to_dict() if inst.breakdown else None,
                "rejection_reason": inst.rejection_reason,
            }
            for inst in final_instances
        ],
        "timings_ms": timings,
        "processing_time_ms": total_ms,
        "saved_paths": saved_paths,
    }

    if save_outputs:
        if out_cfg.get("save_json", True):
            p = save_json(result_payload, out_dir / "results" / f"{stem}_results.json")
            saved_paths["json"] = str(p)
        if out_cfg.get("save_csv", True):
            p = save_instances_csv(
                result_payload["instances"], out_dir / "results" / f"{stem}_results.csv"
            )
            saved_paths["csv"] = str(p)

    return result_payload
