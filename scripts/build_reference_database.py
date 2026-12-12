"""CLI to build or rebuild the handcrafted reference descriptor database."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.descriptor_database import build_reference_database, save_reference_database
from src.io_utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build handcrafted reference descriptor database.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--references-dir", default=None, help="Override references directory.")
    args = parser.parse_args()

    config = load_config(args.config)
    db = build_reference_database(config, references_dir=args.references_dir)
    db_cfg = config.get("database", {})
    npz_path, meta_path = save_reference_database(
        db,
        db_path=db_cfg.get("db_path", "outputs/reference_db.npz"),
        meta_path=db_cfg.get("meta_path", "outputs/reference_db_meta.json"),
    )
    print(f"Built reference database with {len(db.entries)} entries across classes {db.classes()}.")
    print(f"Saved arrays:   {npz_path}")
    print(f"Saved metadata: {meta_path}")


if __name__ == "__main__":
    main()
