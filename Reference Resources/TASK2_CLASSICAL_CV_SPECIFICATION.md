# Guardex AI — Task 2: Classical Computer Vision Object Finder
## Detailed Technical Specification and Implementation Requirements

**Project:** Find and label every Apple and Orange instance in a single photograph  
**Constraint:** No YOLO and no pretrained object detector or pretrained vision model of any kind  
**Implementation:** Python + OpenCV + NumPy, developed with Google Antigravity  
**Target:** Lightweight classical computer vision suitable for edge hardware

---

## 0. Non-negotiable assignment constraints

This document is the source of truth for Task 2. Read it completely before planning or coding.

### Prohibited
Do not use YOLO or any YOLO variant, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLMs, CLIP, DINO, ResNet, MobileNet, EfficientNet, pretrained CNN feature extractors, deep-learning image embeddings, cloud vision APIs, or any hidden pretrained detector/model.

Do not download or load pretrained neural weights. Do not silently introduce a prohibited model through a dependency.

### Allowed and encouraged
Use classical algorithms and handcrafted features:

- OpenCV image processing: BGR/HSV/Lab/grayscale conversions, thresholding, filtering, morphology.
- Foreground segmentation and background cues.
- GrabCut (classical graph-based segmentation).
- Contours and connected components.
- Distance transform and marker-controlled watershed.
- Shape/geometric descriptors.
- HSV/Lab color histograms.
- HOG (Histogram of Oriented Gradients).
- LBP (Local Binary Patterns).
- SIFT and ORB local keypoint descriptors, if available.
- Template matching.
- Brute-force descriptor matching, ratio tests, RANSAC/geometric verification.
- Handcrafted feature similarity and reference matching.
- Optional classical KNN/SVM only if its training data and role are explicitly justified; the baseline must not depend on training an object detector.

**Terminology:** We may build a *handcrafted descriptor reference database*. These descriptors are deterministic feature representations calculated from reference crops. They are not neural embeddings.

---

# 1. Assignment interpretation and agreed scope

The assignment is titled **“Task 2 – Find the objects without an object detector.”**

Scenario: A new product arrives tomorrow; there is no labelled dataset and no time to train a detector, but every instance must still be found.

Task: Take one photo containing 4–5 apples and 4–5 oranges (or similar items) and find and label every instance.

Rule: No YOLO and no pretrained detector of any kind, including SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, and VLMs. Follow the classical computer-vision route: search the image, describe a region, and decide what counts as a match. Keep it lightweight enough for an edge device.

## Agreed object categories

Use exactly two initial categories:

- `apple`
- `orange`

The main demonstration photograph should contain approximately 4–5 apples and 4–5 oranges.

Do not switch to bottles or cartons unless the project owner explicitly changes the scope.

## Agreed capture strategy

Prepare and test both:

1. **Controlled photograph:** plain or visually simple contrasting background, good lighting, objects deliberately arranged, minimal overlap. This is the baseline.
2. **Challenging photograph:** natural/random arrangement, uneven spacing, some objects touching or partially overlapping, and realistic lighting variation. This tests robustness.

The final output must draw an individual bounding box and label for each found instance, with per-class and total counts.

---

# 2. Project objective

Build a complete classical-CV pipeline that:

1. Loads a photograph containing apples and oranges.
2. Preprocesses the image.
3. Generates candidate foreground/object regions without a pretrained detector.
4. Separates individual objects where possible, including touching fruits.
5. Extracts handcrafted descriptors from every candidate region.
6. Compares candidates with a small reference descriptor database for apples and oranges.
7. Assigns `apple`, `orange`, or `unknown`.
8. Rejects weak matches rather than forcing every region into a class.
9. Draws instance-level bounding boxes, labels, and optional similarity scores.
10. Reports apple count, orange count, unknown count, and total accepted count.
11. Saves annotated images, debug masks, and machine-readable results.
12. Runs locally without deep-learning inference.

**Crucial distinction:** Localization (where an object is) and classification (what a region is) are separate tasks. A feature matcher alone does not find every object location in a cluttered image. Candidate-region generation is mandatory.

---

# 3. Agreed architecture: hybrid classical CV

The baseline combines:

- **Localization:** preprocessing + foreground segmentation + contours/connected components + watershed where required.
- **Classification:** handcrafted descriptors + reference matching + calibrated thresholds.
- **Comparative experiment:** template matching and ORB/SIFT local-feature matching for cases where surface texture or markings provide repeatable features.

```text
Input photograph
      |
      v
Image validation and preprocessing
      |
      v
Foreground / candidate region generation
(HSV/Lab segmentation, GrabCut, background cues)
      |
      v
Morphology and connected components
      |
      v
Touching-instance separation
(distance transform + marker-controlled watershed)
      |
      v
Candidate region filtering
(area, dimensions, shape, border/ROI checks)
      |
      v
Handcrafted feature extraction
(HSV/Lab histogram + HOG + LBP + shape)
      |
      v
Reference descriptor matching
(apple references vs orange references)
      |
      v
Decision and unknown rejection
      |
      v
Bounding boxes + labels + counts + saved outputs
```

Comparative branch:

```text
Reference crops -> template matching / ORB or SIFT descriptors
                              |
Input image -----------------+
                              v
             candidate matches + geometric checks
                              |
                       compare with baseline
```

Do not make every technique mandatory in the final inference path. Build the baseline, measure it, and add methods only when they improve the results.

---

# 4. Assumptions and limitations to address

1. Apples and oranges have similar broad shapes. Shape alone cannot reliably distinguish them.
2. Color can be useful but is not universally reliable. Apples may be red, green, or yellow; oranges vary in shade. Do not rely on one narrow color threshold.
3. The controlled photograph should use representative fruit colors and a background that contrasts with them.
4. A single photograph may not contain enough evidence to separate heavily overlapping objects. Report such cases honestly.
5. Watershed depends on a good foreground mask and useful seed markers.
6. ORB/SIFT work best when objects have repeatable local texture or markings. Smooth fruit surfaces may have few useful keypoints.
7. Template matching is sensitive to scale, rotation, and lighting. Treat it as a comparison, not the only solution.
8. A similarity score is not automatically a calibrated probability. Label it `similarity` unless properly calibrated.
9. The system must be able to return `unknown`.
10. This is primarily a single-image assignment. A live camera mode is optional and must not delay a reliable image pipeline.

---

# 5. Repository structure

Use a clean, independently testable structure. Antigravity may refine names if responsibilities remain separate.

```text
Guardex-Task2-Classical-CV/
|
├── configs/
│   ├── default.yaml
│   └── capture_profiles.yaml
|
├── data/
│   ├── input/
│   │   ├── controlled/
│   │   └── challenging/
│   ├── references/
│   │   ├── apple/
│   │   └── orange/
│   └── ground_truth/
|
├── outputs/
│   ├── annotated/
│   ├── masks/
│   ├── debug/
│   └── results/
|
├── src/
│   ├── io_utils.py
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── watershed.py
│   ├── region_proposals.py
│   ├── shape_features.py
│   ├── feature_extraction.py
│   ├── descriptor_database.py
│   ├── similarity.py
│   ├── template_matching.py
│   ├── local_feature_matching.py
│   ├── classification.py
│   ├── visualization.py
│   ├── pipeline.py
│   └── evaluation.py
|
├── scripts/
│   ├── build_reference_database.py
│   ├── run_image.py
│   └── evaluate.py
|
├── tests/
│   ├── test_preprocessing.py
│   ├── test_segmentation.py
│   ├── test_regions.py
│   ├── test_features.py
│   ├── test_matching.py
│   └── test_pipeline.py
|
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

### Module responsibilities

- `io_utils.py`: Read images safely, validate dimensions/channels, save outputs.
- `preprocessing.py`: Color-space conversion, denoising, normalization, optional illumination correction.
- `segmentation.py`: Candidate foreground masks using configurable classical methods.
- `watershed.py`: Marker generation and instance separation for touching fruit.
- `region_proposals.py`: Convert masks/contours/components into candidate crops, boxes, and masks; filter obvious noise.
- `shape_features.py`: Area, perimeter, circularity, aspect ratio, solidity, extent, convexity, equivalent diameter.
- `feature_extraction.py`: HSV/Lab histograms, HOG, LBP and optional ORB/SIFT descriptors.
- `descriptor_database.py`: Build, save, load, version, and validate handcrafted reference descriptors.
- `similarity.py`: Feature normalization, distance functions, weighted scoring and thresholds.
- `template_matching.py`: Optional multi-scale template matching and non-maximum suppression.
- `local_feature_matching.py`: Optional ORB/SIFT matching, ratio filtering, and geometric verification.
- `classification.py`: Combine evidence and return `apple`, `orange`, or `unknown`.
- `visualization.py`: Draw instance boxes, class names, similarity, counts, and debug overlays.
- `pipeline.py`: Orchestrate end-to-end processing.
- `evaluation.py`: Compare predictions with manually recorded ground truth.
- `scripts/build_reference_database.py`: Create reference descriptors from reference crops.
- `scripts/run_image.py`: Run the pipeline on one input image.
- `scripts/evaluate.py`: Evaluate images and save metrics.
- `main.py`: Simple user-facing entry point.

---

# 6. Reference image and descriptor database

## 6.1 Reference data

Create a small, transparent reference set from ordinary photographs/crops of apples and oranges. These are reference images, not labelled training data for an object detector.

```text
data/references/
    apple/
        apple_ref_01.jpg
        apple_ref_02.jpg
        apple_ref_03.jpg
    orange/
        orange_ref_01.jpg
        orange_ref_02.jpg
        orange_ref_03.jpg
```

Use more than one reference per category if possible. Include representative color/surface variation. Avoid relying on one unusually clean example.

Reference crops should contain one fruit with minimal unrelated background. Store metadata describing each crop and any supplied manual mask.

## 6.2 Features to store

### A. Color histograms
- Use HSV and/or Lab.
- Mask background pixels when a usable object mask is available.
- Normalize histograms.
- Compare using Bhattacharyya distance or histogram intersection.
- Keep histogram binning and normalization identical for references and candidates.

### B. HOG
- Compute gradients/HOG on a normalized crop or masked region.
- Use consistent resize and HOG configuration.
- Normalize vectors before distance calculations.
- HOG is handcrafted, not pretrained.

### C. LBP
- Calculate local binary patterns on grayscale or a suitable luminance channel.
- Build a normalized LBP histogram over the object region.
- Keep LBP parameters identical for references and candidates.

### D. Shape
Store selected values such as area, perimeter, circularity, aspect ratio, solidity, extent, and equivalent diameter. Shape is supporting evidence, not the sole apple/orange discriminator.

### E. Optional ORB/SIFT
- Extract local keypoints/descriptors from reference crops.
- Store descriptors per reference.
- Treat ORB/SIFT as classical local-feature algorithms.
- Expect poor matching on smooth or textureless fruit.
- Do not require them to classify every fruit.

## 6.3 Database format

Use an inspectable format such as `.npz` plus JSON metadata, or another documented pickle-free format.

Metadata should include reference ID, class, source path, feature/configuration version, histogram/HOG/LBP parameters, shape values, and optional local descriptor metadata.

The database must be reproducible from the reference images and configuration. Avoid unsafe/untrusted pickle loading.

## 6.4 Database build workflow

1. Load each reference crop.
2. Validate it contains one target fruit.
3. Create/load an object mask.
4. Extract configured handcrafted features.
5. Normalize and store features with metadata.
6. Save the database.
7. Provide a rebuild command after feature settings change.

Do not train a neural network or object detector.

---

# 7. Candidate-region generation and segmentation

This is the most important localization stage. A correct classifier cannot recover objects that were never proposed.

Implement configurable strategies rather than assuming one threshold works for every image.

## 7.1 Preprocessing

- Validate image and preserve original for visualization.
- Resize only if necessary; preserve aspect ratio and record scale.
- Convert BGR to HSV and Lab.
- Apply mild Gaussian/median filtering only if needed.
- Consider illumination normalization only when uneven lighting is present.
- Avoid aggressive smoothing that destroys fruit edges or texture.
- Save intermediate debug images.

## 7.2 Candidate foreground strategies

### Strategy A: Color segmentation
Useful for controlled images with contrasting background and separable fruit colors.

- Build configurable HSV/Lab masks.
- Handle red hue wrap-around in HSV where relevant.
- Support multiple ranges.
- Do not assume all apples are red.
- Keep foreground segmentation and class-color evidence logically separate.
- Apply morphological opening to remove speckles.
- Apply closing to fill small gaps.
- Visually inspect masks.

### Strategy B: GrabCut
Use when a rough foreground/background initialization is available and color thresholds are insufficient.

- Initialize with a rectangle or probable foreground/background masks.
- Run a bounded number of iterations.
- Extract the foreground mask.
- Inspect background leakage and fruit-edge loss.

GrabCut is classical graph-based segmentation, not a pretrained detector.

### Strategy C: Background-based segmentation (optional)
If the photograph uses a controlled, known background, estimate/provide a background model and separate foreground pixels. Do not assume this is reliable on unknown cluttered backgrounds.

## 7.3 Combine candidate masks

- Combine suitable foreground evidence.
- Preserve per-method debug masks.
- Remove tiny components.
- Fill small holes where appropriate.
- Avoid merging separate fruits merely because their colors match.
- Support a configurable ROI if irrelevant regions exist.

## 7.4 Contours and connected components

- Extract external contours or connected components.
- Calculate bounding rectangles and geometric measurements.
- Reject obvious noise using configurable area/dimension constraints.
- Retain candidate masks, not only rectangles, so descriptors can exclude background pixels.
- Use scale-aware thresholds rather than one hard-coded pixel-area value.

---

# 8. Touching-fruit separation with watershed

A foreground mask may merge touching fruits into one component. Implement marker-controlled watershed as the primary classical instance-separation experiment.

Steps:

1. Start from a cleaned binary foreground mask.
2. Calculate the distance transform.
3. Identify local maxima/foreground seed regions using a tunable threshold or peak detection.
4. Identify sure background by dilating the foreground.
5. Calculate the unknown region.
6. Label connected foreground seed components.
7. Apply OpenCV marker-based watershed to the original or suitable color image.
8. Extract individual positive marker regions.
9. Calculate separate masks and bounding boxes.
10. Filter tiny/implausible fragments.
11. Visualize boundaries and labels.

Important:
- Poor masks produce poor watershed results.
- Too many seeds over-segment one fruit.
- Too few seeds leave touching fruit merged.
- Tune on controlled and challenging photographs.
- Do not claim watershed guarantees separation under severe occlusion.
- Preserve original merged component and watershed output for debugging.

If watershed fails, document why and test other classical cues rather than inventing instance boundaries.

---

# 9. Candidate region filtering

For each candidate calculate:

- Bounding-box width and height.
- Aspect ratio.
- Contour area and perimeter.
- Circularity: `4 * pi * area / perimeter^2` (guard against zero perimeter).
- Solidity: contour area / convex hull area.
- Extent: contour area / bounding-box area.
- Equivalent diameter.
- Border-touching status.
- Foreground-mask occupancy.

Use these to reject obvious noise and implausible fragments.

Do not impose overly strict circularity: fruit is not perfectly circular, and perspective/occlusion changes shape.

A border-touching region may be partial. Make the policy configurable: retain with a partial-object flag or reject for full-instance counts.

---

# 10. Handcrafted feature extraction

For each candidate compute the same features with the same parameters as the reference database.

## 10.1 Crop and mask
- Extract candidate crop and corresponding mask.
- Exclude background pixels from color histograms.
- Resize descriptor inputs consistently.
- Preserve aspect ratio or pad consistently; avoid arbitrary distortion.
- Handle small regions safely.
- Return an invalid-feature status if mask/region is inadequate.

## 10.2 Normalization
- Normalize color histograms.
- Normalize HOG vectors consistently.
- Normalize LBP histograms.
- Scale shape features so one dimension does not dominate merely because of units.
- Ensure compatible feature dimensions and finite values.
- Unit-test dimensions and normalization.

## 10.3 Similarity
Use feature-appropriate comparisons:

- Color histogram: Bhattacharyya distance or histogram intersection.
- HOG: cosine similarity or normalized Euclidean distance.
- LBP histogram: histogram distance/intersection.
- Shape: normalized Euclidean distance or weighted rule.
- ORB: Hamming distance.
- SIFT: L2 descriptor distance.

Convert distances into comparable normalized scores only with a documented mapping. Do not combine raw incompatible distances.

## 10.4 Weighted score

An initial conceptual score:

```text
score(class, candidate) =
    w_color * color_similarity
  + w_hog   * hog_similarity
  + w_lbp   * lbp_similarity
  + w_shape * shape_similarity
```

Weights must be configurable and sum to 1. Start with reasonable initial weights, then tune on a small manually checked validation set. Do not claim they are optimal without experiments.

Compare each candidate against all reference descriptors of each class and aggregate best/top-k scores using a documented rule.

## 10.5 Unknown rejection

Return `unknown` if:
- Best class score is below a minimum threshold.
- Difference between best and second-best class is too small.
- Candidate is too small/occluded for reliable features.
- Required feature families are missing or invalid.
- Segmentation mask is poor.

Expose thresholds and tune them on validation examples. Explain false-positive/missed-classification trade-offs.

A similarity score is not a probability unless calibrated.

---

# 11. Comparative experiment: template matching and ORB/SIFT

The primary baseline is segmentation + handcrafted region descriptors. Also implement a small comparison experiment to test whether local-feature/template matching helps.

## 11.1 Template matching
- Use OpenCV `matchTemplate` on selected reference crops.
- Consider multiple reference templates.
- Use multiple scales via image pyramid or explicit scale loop.
- Add rotation search only if necessary.
- Apply an appropriate similarity method.
- Use non-maximum suppression to remove duplicate overlapping match windows.
- Make threshold configurable.
- Evaluate on controlled image first.
- Document scale, rotation, occlusion, and lighting failure modes.

## 11.2 ORB
- Use when objects have repeatable keypoints (labels, marks, texture).
- Detect keypoints/descriptors in reference and target/candidate crops.
- Match with Hamming distance.
- Apply ratio test or suitable cross-check.
- Require minimum good-match count.
- Use RANSAC/geometric verification when enough consistent correspondences exist.
- Convert verified matches to localization only when geometry supports it.
- Avoid duplicate match clusters.
- Expect poor results on smooth, featureless fruit.

## 11.3 SIFT
SIFT may be tested if available in installed OpenCV. It is a classical handcrafted local feature method. Use appropriate descriptor distance and geometric verification. Verify availability before depending on it.

## 11.4 Comparison report
Compare number found, class correctness, duplicate matches, false positives, misses, runtime, and behavior under scale/rotation/lighting. Keep the best-performing method as primary. Do not combine everything blindly.

---

# 12. Classification decision logic

For each candidate:

1. Validate region size and mask.
2. Extract descriptors.
3. Calculate similarity to apple references.
4. Calculate similarity to orange references.
5. Aggregate class scores.
6. Apply minimum-score threshold.
7. Apply best-vs-second-best margin.
8. Apply optional color/shape consistency checks.
9. Return `apple`, `orange`, or `unknown`.
10. Store score breakdown for debugging/evaluation.

For each instance output:
- Instance ID.
- Class label.
- Bounding box `[x1, y1, x2, y2]`.
- Similarity score (not probability unless calibrated).
- Optional feature-score breakdown.
- Partial/low-confidence flags.

If segmentation produces duplicate regions for one fruit, suppress duplicates carefully. Do not suppress two genuinely touching fruits simply because their boxes overlap.

---

# 13. Visualization and output

Save:

1. Original input.
2. Preprocessed image.
3. Foreground mask(s).
4. Contour/component visualization.
5. Watershed marker/instance visualization.
6. Candidate-region boxes.
7. Final annotated image.
8. JSON results.
9. Optional CSV summary.

Final annotated image:
- Clearly distinguish apple, orange, and unknown boxes.
- Label each instance with class and ID.
- Similarity may be shown with `sim=`.
- Show per-class and total counts.

Example JSON (placeholder values only):

```json
{
  "image": "input.jpg",
  "counts": {
    "apple": 5,
    "orange": 4,
    "unknown": 1,
    "total_accepted": 9
  },
  "instances": [
    {
      "id": 1,
      "label": "apple",
      "bbox": [100, 80, 220, 205],
      "similarity": 0.82,
      "status": "accepted"
    }
  ],
  "processing_time_ms": 0.0
}
```

Actual outputs must come from execution, not hard-coded example values.

---

# 14. Evaluation and ground truth

Create a manually verified ground-truth record for each test photograph:

- Actual apple count.
- Actual orange count.
- Approximate bounding box per instance.
- Mark heavily occluded/partial objects.

## Localization
Use IoU:

```text
IoU = area(predicted_box ∩ ground_truth_box)
      / area(predicted_box ∪ ground_truth_box)
```

Choose and document a matching threshold (e.g. 0.5). This is an evaluation criterion, not a detector.

## Counting
Report actual vs predicted apple count, orange count, total count, and absolute count error per class.

## Classification
For matched instances report correct labels, incorrect labels, unknown/rejected instances, and class-wise precision/recall where sample size supports it.

## Runtime
Measure total processing time and time spent in segmentation, watershed, feature extraction/matching. Measure memory if practical. Do not promise FPS/latency before execution. This is a single-image assignment; prioritize lightweight responsive local execution over unsupported real-time claims.

## Test matrix

| Test | Photograph | Purpose |
|---|---|---|
| T1 | Controlled, separated fruit | Baseline localization/classification |
| T2 | Controlled, varied fruit colors | Color descriptor robustness |
| T3 | Natural/random arrangement | Generalization beyond clean layout |
| T4 | Touching fruits | Watershed instance separation |
| T5 | Partial overlap/occlusion | Failure behavior and unknown handling |
| T6 | Different lighting | Color/segmentation robustness |
| T7 | Different scale/distance | Region size and descriptor robustness |

The required assignment demonstration must show one photograph with approximately 4–5 apples and 4–5 oranges. Additional photographs support robustness testing.

---

# 15. Implementation phases and milestones

Antigravity must present a detailed plan before coding.

## Phase 0 — Workspace and constraint audit
- Inspect workspace and existing Task 1 project.
- Keep Task 2 independent.
- Confirm no prohibited model is imported or used.
- Check Python/OpenCV and SIFT/ORB availability.
- Create isolated environment and project structure.
- Document dependencies.

**Exit:** Clean project skeleton and allowed-only dependency list.

## Phase 1 — Image acquisition and preprocessing
- Add controlled and challenging sample images.
- Validate image loading.
- Implement BGR/HSV/Lab conversions.
- Save preprocessing debug outputs.
- Document capture assumptions.

**Exit:** Reproducible preprocessing outputs.

## Phase 2 — Candidate segmentation/localization
- Implement configurable color masks.
- Handle HSV red hue wrap-around where relevant.
- Add morphology.
- Implement GrabCut alternative/fallback.
- Extract contours/components.
- Filter noise and produce candidate boxes.
- Visualize intermediate outputs.

**Exit:** Reasonable candidate regions on controlled photograph.

## Phase 3 — Touching-instance separation
- Implement distance transform.
- Generate foreground markers.
- Apply marker-controlled watershed.
- Extract instance masks and boxes.
- Tune on touching fruit.
- Record over/under-segmentation failures.

**Exit:** Demonstrate separation on at least one touching-fruit case or document precise limitation.

## Phase 4 — Reference descriptor database
- Prepare apple/orange reference crops.
- Implement HSV/Lab histograms, HOG, LBP, shape features.
- Save descriptors and versioned metadata.
- Add rebuild command and tests.

**Exit:** Database builds/reloads reproducibly without pretrained models.

## Phase 5 — Similarity matching/classification
- Implement feature-specific similarities.
- Normalize scores.
- Implement configurable weighted matching.
- Implement unknown rejection.
- Add score breakdown.
- Tune thresholds on validation images.

**Exit:** Candidates can be classified with inspectable evidence.

## Phase 6 — Template/ORB/SIFT comparison
- Implement multi-scale template matching.
- Implement ORB matching.
- Optionally test SIFT if available.
- Add duplicate suppression/geometric verification.
- Compare against baseline.

**Exit:** Comparison report states what helps and where each method fails.

## Phase 7 — End-to-end pipeline
- Integrate segmentation, watershed, features, matching, classification.
- Draw boxes and labels.
- Calculate counts.
- Save annotated image and JSON/CSV.
- Add command-line options.

**Exit:** One command processes the required image and saves outputs.

## Phase 8 — Testing and submission
- Run test matrix.
- Compare predictions with ground truth.
- Record meaningful metrics and runtime.
- Fix reproducible defects.
- Document limitations/setup.
- Prepare final demonstration.

**Exit:** Reproducible, tested submission with honest claims.

---

# 16. Environment and dependencies

Start with a small dependency set:

- Python 3.10 or 3.11, subject to compatibility.
- One OpenCV distribution; use `opencv-contrib-python` only if required for SIFT/extra modules.
- `numpy`
- `scipy` if required for local maxima/peak operations.
- `scikit-image` if required for HOG/LBP utilities.
- `matplotlib` for debug plots.
- `Pillow` only if useful.

Do not install PyTorch, TensorFlow, Ultralytics, Transformers, or embedding-model packages for this task.

Do not install conflicting `opencv-python` and `opencv-contrib-python` distributions in the same environment. Choose one.

Example:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/WSL:

```bash
source .venv/bin/activate
```

Install only selected dependencies from `requirements.txt`.

---

# 17. Configuration

Keep thresholds in configuration, not scattered through source.

Illustrative YAML:

```yaml
input:
  image_path: "data/input/controlled/fruit_scene.jpg"

segmentation:
  method: "hybrid"
  use_hsv: true
  use_lab: true
  use_grabcut_fallback: true
  morphology_kernel_size: 5

regions:
  min_area_ratio: 0.001
  max_area_ratio: 0.60
  retain_border_regions: true

watershed:
  enabled: true
  distance_threshold_ratio: 0.40

features:
  hsv_histogram: true
  hog: true
  lbp: true
  shape: true
  orb: false
  sift: false

matching:
  weights:
    color: 0.40
    hog: 0.25
    lbp: 0.20
    shape: 0.15
  minimum_similarity: 0.0
  minimum_class_margin: 0.0

output:
  save_masks: true
  save_debug: true
  save_annotated: true
  save_json: true
```

These are illustrative starting values, not validated parameters. Select and tune values on actual images. Similarity thresholds depend on feature normalization and must not be copied blindly.

---

# 18. Testing requirements

Write unit tests for:

- Image loading and invalid paths.
- HSV red hue wrap-around.
- Morphological cleanup.
- Contour filtering.
- Circularity and shape calculations.
- Watershed dimensions and label validity.
- Descriptor dimensions and finite values.
- Histogram normalization.
- Similarity score bounds/ordering.
- Unknown rejection.
- Bounding-box clipping and visualization.
- JSON serialization.

Integration tests must process at least one controlled image and verify:
- Pipeline completes.
- Output files are created.
- Counts are non-negative integers.
- Every reported box lies within image bounds.
- Every label is `apple`, `orange`, or `unknown`.
- No deep-learning model is loaded.

Use manually checked ground truth for accuracy evaluation. Avoid brittle tests asserting exact counts before segmentation parameters are tuned.

---

# 19. Definition of done / acceptance criteria

- [ ] No prohibited pretrained detector or vision model is used.
- [ ] Classical image processing and handcrafted features are used.
- [ ] Required image has approximately 4–5 apples and 4–5 oranges.
- [ ] Controlled photograph is processed.
- [ ] Challenging photograph is tested.
- [ ] Candidate regions are generated without a pretrained detector.
- [ ] Touching fruits are addressed using watershed or another documented classical method.
- [ ] Each accepted instance receives an individual bounding box.
- [ ] Each accepted instance is labelled apple or orange.
- [ ] Weak/ambiguous candidates can be labelled unknown.
- [ ] Per-class and total counts are reported.
- [ ] Reference descriptor database can be rebuilt from reference crops.
- [ ] Intermediate masks/debug visualizations can be inspected.
- [ ] Annotated output image is saved.
- [ ] JSON or CSV results are saved.
- [ ] Runtime is measured.
- [ ] Limitations are documented honestly.
- [ ] README setup and execution commands work in a clean environment.

---

# 20. Final demonstration requirements

Prepare a short demonstration showing:

1. Original photograph with approximately 4–5 apples and 4–5 oranges.
2. Foreground segmentation mask.
3. Candidate contours/regions.
4. Watershed result for touching instances, if applicable.
5. Final annotated photograph with one box and label per instance.
6. Apple count, orange count, and total count.
7. Short explanation of handcrafted descriptors and reference matching.
8. Clear statement that no pretrained detector or neural vision model was used.

Include at least one challenging photograph in development/evaluation evidence. Do not claim perfect performance if an object is merged, occluded, or ambiguous.

---

# 21. Instructions to Google Antigravity

## Stage A — Understand and plan first

Before implementation:

1. Read this entire specification.
2. Inspect the workspace and existing Task 1 project; keep Task 2 independent.
3. Summarize the assignment and explicitly list prohibited technologies.
4. Propose architecture, data flow, exact file structure, dependencies, algorithms, tests, milestones, risks, and acceptance criteria.
5. Explain candidate-region generation and touching-fruit separation.
6. Explain the handcrafted reference descriptor database and matching logic.
7. Identify unresolved assumptions about background, fruit colors, and overlap.
8. Flag likely failures, especially smooth fruit surfaces, red/green/yellow variation, similar apple/orange shapes, background similarity, and heavy occlusion.
9. Do not start large-scale coding before presenting the plan.

## Stage B — Implement incrementally after plan review

- Create the project skeleton.
- Implement and test preprocessing.
- Implement segmentation and inspect masks.
- Implement contours and watershed.
- Build reference descriptor database.
- Implement classification and unknown rejection.
- Add template/ORB comparison.
- Integrate visualization and outputs.
- Run evaluation matrix.
- Update README with actual tested commands/results.

At each milestone, run code/tests, inspect actual debug outputs, explain failures and fixes. Do not claim success based only on code being written.

## Stage C — Constraint audit

Before finalizing:
- Search source/dependencies for prohibited model imports.
- Confirm no pretrained neural weights are downloaded or loaded.
- Confirm descriptors are generated by classical algorithms.
- Confirm no cloud vision service is called.
- Document exact algorithms used.

## Engineering priorities

1. Correctly locate individual fruit instances.
2. Separate touching instances as reliably as possible.
3. Correctly classify apple vs orange.
4. Reject uncertain candidates instead of forcing labels.
5. Keep processing lightweight.
6. Produce inspectable intermediate outputs.
7. Provide reproducible evaluation and honest limitations.

---

# 22. Final agreed technical direction

| Area | Agreed choice |
|---|---|
| Task | Task 2 — Find objects without an object detector |
| Categories | Apple and Orange |
| Required scene | One photo with approximately 4–5 of each |
| Capture testing | Controlled and challenging photographs |
| Deep-learning detector | Prohibited |
| Pretrained vision embeddings | Not used |
| Localization baseline | Classical foreground segmentation + contours/components |
| Touching-object handling | Distance transform + marker-controlled watershed |
| Reference representation | Handcrafted descriptors, not neural embeddings |
| Main descriptors | HSV/Lab histograms, HOG, LBP, shape |
| Optional comparison | Template matching, ORB, SIFT |
| Classification | Similarity matching + threshold + unknown rejection |
| Framework | Python + OpenCV + NumPy |
| Output | Per-instance boxes, labels, counts, annotated image, JSON |
| Deployment goal | Lightweight local/edge-friendly execution |

**Core principle:** First find candidate object regions using classical image processing. Then describe each region using handcrafted visual features and compare it with reference descriptors. Localization and classification must remain separate, independently testable stages. No pretrained detector or neural vision model is to be used.
