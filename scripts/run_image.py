"""CLI to run the classical CV object finder on a single image."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io_utils import load_config
from src.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Guardex Task 2 Classical CV pipeline.")
    parser.add_argument("--image", default=None, help="Path to input photograph.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--profile", default=None, help="Optional capture profile (controlled/challenging).")
    parser.add_argument("--no-save", action="store_true", help="Do not write output files to disk.")
    args = parser.parse_args()

    config = load_config(args.config, profile=args.profile)
    image_path = args.image or config.get("input", {}).get("image_path")
    if not image_path:
        raise ValueError("No input image provided via --image or config.input.image_path.")

    result = run_pipeline(image_path, config, save_outputs=not args.no_save)
    print(json.dumps(result["counts"], indent=2))
    print(f"Total time: {result['processing_time_ms']} ms")
    if result["saved_paths"]:
        print("Saved outputs:")
        for k, v in result["saved_paths"].items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
