# Guardex AI — Task 2: Classical Computer Vision Object Finder

Find and label every **apple** and **orange** instance in a photograph (4–5 of each) using **pure classical computer vision** — **no YOLO, no SSD/Faster R-CNN/DETR/SAM/Grounding DINO/OWL-ViT/VLMs, no pretrained CNN/ViT embeddings, and no neural detector training**.

## Approach & Architecture

Localization and classification are strictly separated:

1. **Preprocessing (`src/preprocessing.py`)**: Safe BGR loading, aspect-ratio-preserving resize, Gaussian denoising, BGR→HSV & BGR→Lab conversion, and optional L-channel CLAHE.
2. **Foreground Segmentation (`src/segmentation.py`)**: Multi-range HSV thresholding (including red hue wrap-around) + Lab chroma masking, morphological opening/closing/hole-filling, and classical GrabCut fallback.
3. **Touching-Instance Separation (`src/watershed.py`)**: Euclidean distance transform, local-maxima peak seed extraction, and marker-controlled `cv2.watershed()`.
4. **Candidate Region Filtering (`src/region_proposals.py`, `src/shape_features.py`)**: Scale-aware area, circularity, solidity, extent, aspect-ratio, and configurable border-touching policy.
5. **Handcrafted Descriptor Database (`src/feature_extraction.py`, `src/descriptor_database.py`)**: Masked HSV + Lab color histograms, aspect-preserved HOG, masked uniform LBP texture histograms, and normalized shape vectors stored in pickle-free `.npz` + `.json`.
6. **Classification & Unknown Rejection (`src/similarity.py`, `src/classification.py`)**: Weighted feature-specific similarities (`[0, 1]`) with minimum-similarity and class-margin thresholds to label `apple`, `orange`, or `unknown`.
7. **Comparative Experiment (`src/template_matching.py`, `src/local_feature_matching.py`)**: Isolated multi-scale `cv2.matchTemplate` + NMS and ORB/SIFT + RANSAC comparison.

## Ubuntu Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Adding Your Photographs & Reference Crops

Because no real controlled/challenging photographs are included yet, place your images in:

- **Reference crops** (one fruit per crop, covering red/green/yellow apples and varied oranges):
  - `data/references/apple/` (e.g., `apple_ref_01.jpg`, ...)
  - `data/references/orange/` (e.g., `orange_ref_01.jpg`, ...)
- **Test photographs** (~4–5 apples and ~4–5 oranges):
  - `data/input/controlled/` (plain contrasting background, separated fruits)
  - `data/input/challenging/` (touching fruits, uneven lighting, natural layout)
- **Ground truth (optional for evaluation)**:
  - `data/ground_truth/<scene>.json` (`{"instances": [{"label": "apple", "bbox": [x1, y1, x2, y2]}, ...]}`)

## Usage

### 1. Build Reference Descriptor Database
```bash
.venv/bin/python scripts/build_reference_database.py --config configs/default.yaml
```

### 2. Run on a Photograph
```bash
.venv/bin/python main.py --image data/input/controlled/fruit_scene.jpg --profile controlled
# or for challenging scenes:
.venv/bin/python main.py --image data/input/challenging/fruit_scene.jpg --profile challenging
```
Outputs are saved under `outputs/` (`annotated/`, `masks/`, `debug/`, `results/`).

### 3. Run Template Matching & ORB/SIFT Comparison
```bash
.venv/bin/python scripts/run_comparison.py --image data/input/controlled/fruit_scene.jpg
```

### 4. Evaluate Against Ground Truth
```bash
.venv/bin/python scripts/evaluate.py --image data/input/controlled/fruit_scene.jpg --gt data/ground_truth/fruit_scene.json
```

### 5. Run Unit & Integration Tests
```bash
.venv/bin/pytest -v
```

## Verified Status & Limitations

- **Unit & integration tests:** `16 passed in 0.86s` in Ubuntu `.venv` (synthetic multi-fruit controlled + touching-circle scenes, zero prohibited deep-learning packages imported).
- **Real-photo evaluation:** Pending capture/placement of real controlled and challenging photographs in `data/input/` and `data/references/`.
- **Known classical CV limitations:** Smooth fruit surfaces yield few repeatable ORB/SIFT keypoints; green/yellow apples and pale oranges can overlap under warm lighting; heavy occlusion may cause watershed over- or under-segmentation; `similarity` is a deterministic handcrafted score, not a calibrated probability.
