# Changes, Fixes & Reviewer-Revision Notes (`CHANGES.md`)

This document records all critical bugs fixed, broken training code restored, Kaggle-to-VS-Code adaptations made, and journal-revision audit/evaluation enhancements added across the `ganglion_project` codebase.

---

## A. Bugs That Invalidated Results (Most Critical)

1. **Train/Validation/Test Leakage (U-Net, Mask R-CNN, Faster R-CNN, YOLOv8-seg):**
   * Tiles are extracted with overlap, and splitting at the tile or raw image level caused overlapping tiles and Roboflow augmented copies (`NAME_jpg.rf.<hash>.jpg`) of the same slide to appear across splits.
   * The 955 dataset images originate from **330 unique source slides** (`230` train / `50` val / `50` test slide-level split by default, or patient-level when `--patient-map` is provided).
   * **Fix:** Splits are built at the source slide/patient level (`ganglion/data.py::build_split_index`) and shared across all models, keeping all copies and tiles of a slide on one side. Model selection uses `val` strictly, while final reported metrics come strictly from held-out `test`. *(Note: Leakage-free test metrics may be lower than earlier leaked metrics—this reflects true generalization rather than a regression.)*

2. **Incorrect Parsing of Box-Format Labels:**
   * Across 41 label files (slides 201, 202, 210), 62 annotation lines use YOLO bounding-box format (`class cx cy w h`) instead of polygon coordinates.
   * Notebooks previously treated these rows as 2-point polygons—producing degenerate 1-pixel lines in U-Net/Mask R-CNN/YOLOv8 or skipping them in Faster R-CNN—corrupting or dropping annotations on those slides.
   * **Fix:** Box-format rows are converted into proper rectangular polygons before rasterization/mask/box generation.

3. **Inconsistent Diseased vs. Non-Diseased Routing:**
   * Some notebooks routed samples using strict exact class combinations (dropping mixed class images such as `(1,2)` and `(3,4)`), whereas Faster R-CNN treated any diseased class presence as diseased.
   * **Fix:** Unified routing via `--mixed-policy diseased` (default, using all 955 images) with `--mixed-policy drop` available if legacy dropped-mixture behavior is needed.

---

## B. Broken Training & Evaluation Code Restored

4. **Mask R-CNN:** The training loop was commented out, `NUM_EPOCHS` was set to `1`, and ablation referenced an undefined/commented-out `evaluate_extended` function (`NameError`). Restored active training, evaluation, and ablation routines.
5. **Faster R-CNN:** Undefined resume helpers (`load_run_from_checkpoint`, `resume_train_frcnn`), single-arm ablation lists causing empty Wilcoxon loops, and Kaggle-specific checkpoint-zip cells were replaced with clean `--resume` support and multi-arm ablations (`baseline`, `clahe`, `aug`, `both`).
6. **Missing Baseline Arm in Ablations:** Previously, when `baseline` was omitted or commented out in ablation lists, `"vs baseline"` comparisons treated the first run (`clahe`) as the baseline. `baseline` is now explicitly the first arm.
7. **YOLOv8-seg Evaluation & Runtime:** Removed `val(conf=0.5)` behavior that penalized recall/mAP in favor of standard low-confidence evaluation (`ultralytics_val_*.json`), wired `--workers` properly, and removed Jupyter-only `!pip install` cells.
8. **Wilcoxon Edge-Case Handling:** Added safe handling when paired per-sample scores between two ablation arms are identical so `scipy` Wilcoxon tests do not crash.

---

## C. Kaggle to VS Code & Workstation Adaptation

9. Replaced hardcoded `/kaggle/...` paths with relative project paths (`dataset/`, `work/`, `outputs/`) plus `--data-root` and `GANGLION_DATA` overrides.
10. Converted notebook workflows into modular `.py` scripts guarded by `if __name__ == "__main__":` with `argparse` flags (`--smoke`, `--resume`, `--ablation`, `--epochs`, `--batch-size`, `--workers`, `--device`, `--arms`, `--force-prepare`, `--mixed-policy`, `--patient-map`).
11. Saved plots directly to disk (`curves_*.png`, `vis/*.png`, `outputs/visuals/*.jpg`) instead of blocking on `plt.show()`.
12. Removed the `shapely` dependency in favor of pure NumPy/OpenCV polygon and mask operations to simplify cross-platform Python/PyTorch environment setup.
13. Cached prepared tiles, splits, and YOLO datasets in `work/`, automatically rebuilding stale caches when split configurations change.
14. Centralized dataset loading/splitting in `ganglion/data.py` and evaluation/bootstrap CI metrics in `ganglion/metrics.py`.

---

## D. Algorithmic & Metric Refinements

15. **Class Weights & Sampling:** Computed U-Net class weights / `pos_weight` strictly from the **train** split and sampled random subsets instead of taking the first `N` sorted items.
16. **Unified Selection Criterion:** Main runs and ablation arms share consistent training and checkpoint selection (`0.6 * Dice + 0.4 * Acc` on `val`).
17. **Neutral No-Detection Probability for AUC:** When no detections are predicted, fallback probability for ROC-AUC is set to neutral `0.5` rather than leaking ground-truth labels into a confident-wrong score, while still counting misses properly.
18. **Faster Hausdorff Computation:** Computed Hausdorff distance over boundary contours/points rather than all dense mask pixels.
19. **Unified Label Convention:** Standardized `0 = diseased (positive)`, `1 = non-diseased`, and `y_prob = P(non-diseased)` across evaluation modules.

---

## E. Preserved Design Choices & Important Caveats

* **Faster R-CNN Proxy Metrics:** In single-class detection mode, Faster R-CNN produces bounding boxes rather than pixel masks, so pixel Dice/IoU are computed from filled predicted boxes as a spatial proxy and are not directly equivalent to pixel/instance mask segmentation from U-Net or Mask R-CNN. Use `--two-class` when explicit two-class tile classification is desired.
* **Per-Model Tile Geometry:** Each architecture retains its designated tiling configuration (`128x128` with stride `96` for U-Net; `320x320` with stride `240` for Mask R-CNN and YOLOv8-seg; `320x320` for Faster R-CNN) while sharing the exact same slide/patient split.
* **Stain Normalization Note:** The codebase implements CLAHE (`clahe`) and data augmentation (`aug`), not Vahadane stain normalization; ensure manuscript text accurately reflects CLAHE rather than unimplemented stain normalization steps.

---

## F. Journal-Revision & Audit Additions

* **`dataset_audit.py` & `make_data_figures.py`:** Reconciles dataset counts (`330` slides across `955` files; `308 × 3 + 9 × 2 + 13 × 1` Roboflow copies), explains per-class totals (`989` / `986` / `955`), generates patient mapping templates and anonymized manifests (`split_manifest_ANONYMISED.csv`), and produces audit figures while keeping `PRIVATE_do_not_release/` isolated.
* **`build_multiscale_patches.py`:** Builds multi-scale patches and measures actual on-disk sizes and manifests.
* **`make_tables.py`:** Aggregates `report_main_test.json` and `ablation_test_results.csv` into `outputs/tables/table7_benchmark.csv`, `table7_benchmark.md`, `table8_ablation.csv`, and `table_checks.txt`, running F1/precision/recall consistency checks, slide/patient cluster bootstrap 95% CIs, paired Wilcoxon tests with Holm step-down adjustment, and `[DISCUSS]` flags when a single arm outperforms `both`.
* **`inter_observer_agreement.py`:** Prepares blinded subsets for second-reader annotation and computes agreement metrics (`kappa`, Dice, F1, and confidence intervals) once secondary labels are provided.
