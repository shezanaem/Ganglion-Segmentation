# Ganglion Cells — U-Net / Mask R-CNN / Faster R-CNN / YOLOv8-seg

Leakage-free histopathological segmentation and detection benchmark across **U-Net** (classic U-Net and U-Net + ResNet50), **Mask R-CNN**, **Faster R-CNN**, and **YOLOv8-seg** on the Ganglion Cells dataset (`330` unique slides split `230` train / `50` val / `50` test with zero slide leakage across splits).

## Project Structure

```text
ganglion_project/
├─ ganglion/                    # Shared configuration, dataset prep/loading, and metrics
│  ├─ __init__.py
│  ├─ config.py
│  ├─ data.py
│  └─ metrics.py
├─ train_unet.py                # Classic U-Net and U-Net + ResNet50 (128x128 tiles, stride 96)
├─ train_maskrcnn.py            # Mask R-CNN instance segmentation & ablations (320x320 tiles, stride 240)
├─ train_fasterrcnn.py          # Faster R-CNN object detection & ablations (320x320 tiles)
├─ train_yolov8.py              # YOLOv8-seg segmentation & ablations (320x320 tiles, stride 240)
├─ prepare_data.py              # Dataset preparation and inspection
├─ dataset_audit.py             # Slide/patient split, tile count, and class distribution audit
├─ make_data_figures.py         # Dataset figures and flowcharts
├─ build_multiscale_patches.py  # Multi-scale patch builder and disk size measurement
├─ inter_observer_agreement.py  # Blinded subset generation and inter-observer agreement metrics
├─ make_tables.py               # Builds benchmark/ablation tables + consistency checks
├─ make_jpeg_visuals.py         # Generates summary figures for manuscript/reporting
├─ check_env.py                 # Environment and dataset verification
├─ requirements.txt
├─ .gitignore
├─ dataset/                     # Raw dataset (gitignored)
├─ work/                        # Cached tiles, splits, and intermediate artifacts (gitignored)
├─ runs/                        # Training runs (gitignored)
└─ outputs/                     # Checkpoints (gitignored), reports, tables, and visuals
```

## One-Time Setup

1. **Dataset.** Extract `GANGLION_CELLS_DETECTION_v5i_yolov12.zip` into `dataset/` so that the following path exists:
   ```text
   dataset/GANGLION CELLS DETECTION.v5i.yolov12/entireimages/images
   ```
   *(If stored elsewhere, pass `--data-root "<path_to_dataset_root>"` to commands.)*

2. **Environment & Dependencies.** Activate your environment (for example `source sprung/bin/activate` on the lab workstation or `.venv` on your local machine), install requirements, and run the environment check:
   ```bash
   pip install -r requirements.txt
   python check_env.py
   ```
   > On the first run, pretrained backbone/model weights are downloaded and cached locally (ResNet-50 ~100 MB, Mask/Faster R-CNN ~170 MB, YOLOv8 ~7 MB).

## Running Training, Ablations, and Evaluation

```bash
# Smoke test (quick sanity check)
python train_unet.py --smoke

# Main training & evaluation
python train_unet.py
python train_unet.py --arch unet
python train_fasterrcnn.py --epochs 50 --batch-size 8 --workers 0
python train_maskrcnn.py --epochs 50 --batch-size 8 --workers 0
python train_yolov8.py

# Preprocessing ablations (baseline, clahe, aug, both)
python train_unet.py --ablation
python train_fasterrcnn.py --ablation --resume --epochs 50 --batch-size 8 --workers 0
python train_maskrcnn.py --ablation --resume --epochs 50 --batch-size 8 --workers 0
python train_yolov8.py --ablation

# Audit, summary tables, and visuals
python dataset_audit.py
python make_tables.py
python make_jpeg_visuals.py
```

Common CLI flags across scripts: `--epochs N`, `--batch-size N`, `--workers N`, `--device cpu|cuda`, `--arms baseline clahe aug both`, `--force-prepare`, `--mixed-policy diseased|drop`, and `--resume`.

## Key Outputs & Evaluation Notes

* **Leakage-Free Split:** `330` unique slides divided into `230` train, `50` validation (strictly for model selection), and `50` held-out test slides (strictly for reported metrics and slide/patient cluster bootstrap 95% confidence intervals).
* **Consolidated Tables (`outputs/tables/`):** `table7_benchmark.csv`, `table7_benchmark.md`, `table8_ablation.csv`, and `table_checks.txt`.
* **Per-Model Reports:** `outputs/<model>/report_main_test.json` and `outputs/<model>/ablation_test_results.csv`.
* **Privacy & Release:** Keep `PRIVATE_do_not_release/` private; use `outputs/dataset_audit/split_manifest_ANONYMISED.csv` for public/anonymized release.
