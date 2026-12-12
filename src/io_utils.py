"""I/O utilities for safe image loading, configuration management, and result export."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_config(
    config_path: str | Path = "configs/default.yaml",
    profile: str | None = None,
    profiles_path: str | Path = "configs/capture_profiles.yaml",
) -> dict[str, Any]:
    """Load YAML configuration and optionally apply a capture profile override."""
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_file}")
    with cfg_file.open("r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f) or {}

    if profile:
        prof_file = Path(profiles_path)
        if not prof_file.exists():
            raise FileNotFoundError(f"Capture profiles file not found: {prof_file}")
        with prof_file.open("r", encoding="utf-8") as f:
            profiles_data = yaml.safe_load(f) or {}
        profiles = profiles_data.get("profiles", {})
        if profile not in profiles:
            available = ", ".join(sorted(profiles.keys()))
            raise ValueError(f"Unknown profile '{profile}'. Available: {available}")
        config = deep_merge(config, profiles[profile])

    return config


def load_image(image_path: str | Path) -> np.ndarray:
    """Safely load a BGR image and validate dimensions and channels."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError(f"Failed to decode valid color image from: {path}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {img.shape} for {path}")
    return img


def save_image(image: np.ndarray, output_path: str | Path) -> Path:
    """Save an image to disk, creating parent directories if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise IOError(f"Failed to write image to: {path}")
    return path


def save_json(data: dict[str, Any], output_path: str | Path) -> Path:
    """Serialize dictionary to formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def save_instances_csv(instances: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write instance detection summary to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "label", "x1", "y1", "x2", "y2", "similarity", "status"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for inst in instances:
            bbox = inst["bbox"]
            writer.writerow(
                {
                    "id": inst["id"],
                    "label": inst["label"],
                    "x1": bbox[0],
                    "y1": bbox[1],
                    "x2": bbox[2],
                    "y2": bbox[3],
                    "similarity": round(float(inst["similarity"]), 4),
                    "status": inst.get("status", "accepted"),
                }
            )
    return path
