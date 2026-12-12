"""Handcrafted reference descriptor database: build, save (.npz + .json), load, and validate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.feature_extraction import HandcraftedFeatures, extract_region_features
from src.io_utils import load_image, save_json
from src.preprocessing import preprocess_image
from src.segmentation import segment_foreground
from src.shape_features import ShapeMetrics, compute_mask_shape

SCHEMA_VERSION = "1.0.0"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class ReferenceEntry:
    """Single reference crop descriptor record."""

    ref_id: str
    class_label: str
    source_path: str
    features: HandcraftedFeatures
    shape_dict: dict[str, Any]


@dataclass
class ReferenceDatabase:
    """In-memory collection of handcrafted reference descriptors."""

    entries: list[ReferenceEntry]
    schema_version: str
    config_hash: str
    feature_config: dict[str, Any]

    def classes(self) -> list[str]:
        return sorted({e.class_label for e in self.entries})

    def by_class(self, class_label: str) -> list[ReferenceEntry]:
        return [e for e in self.entries if e.class_label == class_label]


def compute_feature_config_hash(config: dict[str, Any]) -> str:
    """Compute deterministic hash of feature extraction configuration."""
    feat_cfg = config.get("features", {})
    payload = json.dumps(feat_cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _extract_reference_mask(
    pre_bgr: np.ndarray,
    pre_hsv: np.ndarray,
    pre_lab: np.ndarray,
    pre_gray: np.ndarray,
    mask_path: Path | None,
    config: dict[str, Any],
) -> np.ndarray:
    """Load supplied reference mask or segment foreground cleanly."""
    h, w = pre_bgr.shape[:2]
    if mask_path is not None and mask_path.exists():
        m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if m is not None and m.size > 0:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            return np.where(m > 127, 255, 0).astype(np.uint8)

    if config.get("database", {}).get("auto_segment_references", True):
        from src.preprocessing import PreprocessedImage

        pre_obj = PreprocessedImage(
            original_bgr=pre_bgr,
            bgr=pre_bgr,
            hsv=pre_hsv,
            lab=pre_lab,
            gray=pre_gray,
            scale_x=1.0,
            scale_y=1.0,
        )
        seg = segment_foreground(pre_obj, config)
        if np.count_nonzero(seg.mask) > int(0.05 * h * w):
            return seg.mask

    # Fallback: central elliptical mask assuming centered reference crop
    ellipse_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(ellipse_mask, (w // 2, h // 2), (max(1, int(w * 0.42)), max(1, int(h * 0.42))), 0, 0, 360, 255, -1)
    return ellipse_mask


def build_reference_database(
    config: dict[str, Any],
    references_dir: str | Path | None = None,
) -> ReferenceDatabase:
    """Build handcrafted reference database from class subdirectories (apple/, orange/)."""
    db_cfg = config.get("database", {})
    ref_root = Path(references_dir or db_cfg.get("references_dir", "data/references"))
    if not ref_root.exists():
        raise FileNotFoundError(f"References directory not found: {ref_root}")

    entries: list[ReferenceEntry] = []
    for class_dir in sorted(p for p in ref_root.iterdir() if p.is_dir()):
        class_label = class_dir.name.lower()
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if img_path.stem.endswith("_mask"):
                continue

            bgr = load_image(img_path)
            pre = preprocess_image(bgr, config)
            mask_candidate = img_path.with_name(f"{img_path.stem}_mask.png")
            mask = _extract_reference_mask(
                pre.bgr, pre.hsv, pre.lab, pre.gray, mask_candidate, config
            )

            shape = compute_mask_shape(mask)
            if shape is None:
                h, w = mask.shape[:2]
                shape = ShapeMetrics(
                    area=float(h * w),
                    perimeter=float(2 * (h + w)),
                    circularity=0.78,
                    aspect_ratio=w / float(max(1, h)),
                    solidity=1.0,
                    extent=1.0,
                    equivalent_diameter=float(np.sqrt(4.0 * h * w / np.pi)),
                    border_touching=False,
                    bbox=(0, 0, w, h),
                )

            feats = extract_region_features(
                pre.hsv, pre.lab, pre.gray, mask, shape, config
            )
            if not feats.valid:
                continue

            entries.append(
                ReferenceEntry(
                    ref_id=f"{class_label}_{img_path.stem}",
                    class_label=class_label,
                    source_path=str(img_path),
                    features=feats,
                    shape_dict=shape.to_dict(),
                )
            )

    if not entries:
        raise ValueError(f"No valid reference images found in {ref_root}")

    return ReferenceDatabase(
        entries=entries,
        schema_version=SCHEMA_VERSION,
        config_hash=compute_feature_config_hash(config),
        feature_config=dict(config.get("features", {})),
    )


def save_reference_database(
    db: ReferenceDatabase,
    db_path: str | Path = "outputs/reference_db.npz",
    meta_path: str | Path = "outputs/reference_db_meta.json",
) -> tuple[Path, Path]:
    """Save reference database to pickle-free .npz arrays and JSON metadata."""
    npz_file = Path(db_path)
    npz_file.parent.mkdir(parents=True, exist_ok=True)

    color_mat = np.stack([e.features.color_hist for e in db.entries], axis=0)
    hog_mat = np.stack([e.features.hog_vec for e in db.entries], axis=0)
    lbp_mat = np.stack([e.features.lbp_hist for e in db.entries], axis=0)
    shape_mat = np.stack([e.features.shape_vec for e in db.entries], axis=0)

    np.savez_compressed(
        npz_file,
        color_hist=color_mat,
        hog_vec=hog_mat,
        lbp_hist=lbp_mat,
        shape_vec=shape_mat,
    )

    meta = {
        "schema_version": db.schema_version,
        "config_hash": db.config_hash,
        "feature_config": db.feature_config,
        "count": len(db.entries),
        "entries": [
            {
                "index": idx,
                "ref_id": e.ref_id,
                "class_label": e.class_label,
                "source_path": e.source_path,
                "shape": e.shape_dict,
            }
            for idx, e in enumerate(db.entries)
        ],
    }
    meta_file = save_json(meta, meta_path)
    return npz_file, meta_file


def load_reference_database(
    db_path: str | Path = "outputs/reference_db.npz",
    meta_path: str | Path = "outputs/reference_db_meta.json",
    expected_config: dict[str, Any] | None = None,
) -> ReferenceDatabase:
    """Load and validate reference database without pickle."""
    npz_file = Path(db_path)
    meta_file = Path(meta_path)
    if not npz_file.exists() or not meta_file.exists():
        raise FileNotFoundError(f"Reference DB files not found: {npz_file}, {meta_file}")

    with meta_file.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible DB schema_version '{meta.get('schema_version')}', expected '{SCHEMA_VERSION}'"
        )

    if expected_config is not None:
        exp_hash = compute_feature_config_hash(expected_config)
        if meta.get("config_hash") != exp_hash:
            raise ValueError(
                f"Reference DB config_hash '{meta.get('config_hash')}' does not match current feature config '{exp_hash}'. Rebuild DB."
            )

    arrays = np.load(npz_file, allow_pickle=False)
    color_mat = arrays["color_hist"]
    hog_mat = arrays["hog_vec"]
    lbp_mat = arrays["lbp_hist"]
    shape_mat = arrays["shape_vec"]

    entries: list[ReferenceEntry] = []
    for item in meta["entries"]:
        idx = int(item["index"])
        feats = HandcraftedFeatures(
            color_hist=color_mat[idx].astype(np.float32),
            hog_vec=hog_mat[idx].astype(np.float32),
            lbp_hist=lbp_mat[idx].astype(np.float32),
            shape_vec=shape_mat[idx].astype(np.float32),
            valid=True,
        )
        entries.append(
            ReferenceEntry(
                ref_id=item["ref_id"],
                class_label=item["class_label"],
                source_path=item["source_path"],
                features=feats,
                shape_dict=item.get("shape", {}),
            )
        )

    return ReferenceDatabase(
        entries=entries,
        schema_version=meta["schema_version"],
        config_hash=meta["config_hash"],
        feature_config=meta.get("feature_config", {}),
    )
