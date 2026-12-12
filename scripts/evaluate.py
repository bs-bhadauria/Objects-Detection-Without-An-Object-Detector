"""CLI to evaluate pipeline predictions against manually verified ground truth JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import evaluate_prediction
from src.io_utils import load_config, save_json
from src.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Task 2 pipeline against ground truth.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument("--gt", required=True, help="Ground truth JSON path.")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML path.")
    parser.add_argument("--profile", default=None, help="Optional capture profile.")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU matching threshold.")
    args = parser.parse_args()

    config = load_config(args.config, profile=args.profile)
    pred = run_pipeline(args.image, config, save_outputs=True)
    metrics = evaluate_prediction(pred, args.gt, iou_threshold=args.iou)

    out_dir = Path(config.get("output", {}).get("output_dir", "outputs")) / "results"
    out_path = save_json(metrics, out_dir / f"{Path(args.image).stem}_eval.json")
    print(json.dumps(metrics, indent=2))
    print(f"Evaluation saved to {out_path}")


if __name__ == "__main__":
    main()
