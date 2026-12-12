# Antigravity Task Prompt — Guardex AI Task 2

Read `TASK2_CLASSICAL_CV_SPECIFICATION.md` completely before doing anything.

We are implementing Guardex AI's second internship assignment: find and label every apple and orange instance in a photograph containing approximately 4–5 apples and 4–5 oranges, without using any object detector or pretrained vision model.

## Mandatory restrictions

Do not use YOLO, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLMs, CLIP, DINO, ResNet, MobileNet, pretrained CNN feature extractors, deep-learning embeddings, cloud vision APIs, or any hidden pretrained detector.

Use classical computer vision only: OpenCV image processing, segmentation, contours, connected components, watershed, geometric descriptors, color histograms, HOG, LBP, and optional SIFT/ORB/template matching.

## Agreed approach

Build a hybrid classical pipeline:

1. Image preprocessing.
2. Candidate foreground segmentation (HSV/Lab and/or GrabCut; evaluate the actual background).
3. Morphological cleanup.
4. Contour/connected-component candidate extraction.
5. Distance-transform and marker-controlled watershed for touching fruit.
6. Candidate region filtering using geometry.
7. Handcrafted descriptor extraction: HSV/Lab histograms, HOG, LBP, and shape.
8. Build a reference descriptor database from ordinary apple and orange reference crops.
9. Compare candidate descriptors against reference descriptors.
10. Classify as `apple`, `orange`, or `unknown` using explicit thresholds and a class-margin rule.
11. Draw individual bounding boxes and labels.
12. Save annotated image, debug masks, counts, JSON/CSV, and runtime.

Also implement a small comparison experiment using multi-scale template matching and ORB (optionally SIFT if available). Compare the results; do not force these methods into the final pipeline if they do not help.

## Capture/testing strategy

Test both:
- A controlled photograph with clear lighting, simple contrasting background, and separated fruits.
- A challenging photograph with random placement, some touching/partial overlap, and realistic lighting.

The required assignment demonstration should show approximately 4–5 apples and 4–5 oranges in one photograph.

## Your first response must be a plan, not code

Before implementation, inspect the workspace and this specification. Then present:

- Your understanding of the assignment and prohibited technologies.
- Proposed architecture and data flow.
- Exact project file structure.
- Dependency/environment plan.
- Segmentation strategy and fallback.
- Watershed instance separation plan.
- Reference descriptor database design.
- Similarity score and unknown-rejection logic.
- Template/ORB comparison plan.
- Evaluation metrics and test matrix.
- Milestones, risks, assumptions, and acceptance criteria.

Call out where the approach may fail, especially smooth fruit surfaces, red/green/yellow color variation, similar apple/orange shapes, background similarity, and heavy occlusion. Do not make unsupported claims.

Wait for the plan to be reviewed before beginning the full implementation. After approval, implement one milestone at a time, run the code and tests, inspect actual debug outputs, and update documentation with measured results only.

The full requirements, acceptance criteria, and technical details are in `TASK2_CLASSICAL_CV_SPECIFICATION.md`. That file takes precedence if this prompt is shorter or ambiguous.
