"""CLI to compare multi-scale template matching and ORB/SIFT against the baseline pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io_utils import load_config, load_image, save_json
from src.local_feature_matching import run_local_feature_comparison
from src.pipeline import run_pipeline
from src.preprocessing import preprocess_image
from src.template_matching import run_multiscale_template_matching


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare classical baseline vs. Template/ORB/SIFT.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML path.")
    parser.add_argument("--profile", default=None, help="Optional capture profile.")
    args = parser.parse_args()

    config = load_config(args.config, profile=args.profile)
    ref_dir = config.get("database", {}).get("references_dir", "data/references")

    baseline = run_pipeline(args.image, config, save_outputs=False)

    raw_bgr = load_image(args.image)
    pre = preprocess_image(raw_bgr, config)

    t0 = time.perf_counter()
    tmpl_dets = run_multiscale_template_matching(pre.bgr, ref_dir, config)
    tmpl_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    local_res = run_local_feature_comparison(pre.bgr, ref_dir, config, use_sift=True)
    local_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    report = {
        "image": args.image,
        "baseline": {
            "counts": baseline["counts"],
            "processing_time_ms": baseline["processing_time_ms"],
        },
        "template_matching": {
            "total_detections": len(tmpl_dets),
            "apple_count": sum(1 for d in tmpl_dets if d.label == "apple"),
            "orange_count": sum(1 for d in tmpl_dets if d.label == "orange"),
            "processing_time_ms": tmpl_ms,
        },
        "local_features": {
            "processing_time_ms": local_ms,
            "matches": [
                {
                    "label": r.label,
                    "template": r.template_name,
                    "method": r.method,
                    "ref_kp": r.ref_keypoints,
                    "target_kp": r.target_keypoints,
                    "good_matches": r.good_matches,
                    "inliers": r.inliers,
                    "localized": r.localized_bbox is not None,
                }
                for r in local_res
            ],
        },
    }

    out_path = save_json(
        report,
        Path(config.get("output", {}).get("output_dir", "outputs"))
        / "results"
        / f"{Path(args.image).stem}_comparison.json",
    )
    print(f"Comparison report saved to {out_path}")
    print(f"Baseline: {baseline['counts']} in {baseline['processing_time_ms']} ms")
    print(f"Template matching: {len(tmpl_dets)} detections in {tmpl_ms} ms")
    print(f"ORB/SIFT checks: {len(local_res)} evaluations in {local_ms} ms")


if __name__ == "__main__":
    main()
