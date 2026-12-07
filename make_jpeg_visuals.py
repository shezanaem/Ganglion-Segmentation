#!/usr/bin/env python
"""Generate high-resolution JPEG visual representations of:
1. Dataset Characteristics (class distribution & foreground/background pixel distribution)
2. Dataset Splitting (train/val/test image & slide/patient counts)
3. Per-model Training vs Validation Accuracy/Score and Loss curves
4. Comparative Analysis of All Models (curves and bar chart separately)

Usage:
    source sprung/bin/activate
    python make_jpeg_visuals.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_ROOT = Path("outputs")
FIG_DIR = OUT_ROOT / "figures_jpeg"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("Faster R-CNN", "fasterrcnn"),
    ("YOLOv8-seg", "yolov8"),
    ("U-Net", "unet_plain"),
    ("U-Net + ResNet50", "unet_resnet50"),
    ("Mask R-CNN", "maskrcnn"),
]


def plot_dataset_characteristics():
    t4_path = OUT_ROOT / "dataset_audit" / "table4_class_distribution.csv"
    t5_path = OUT_ROOT / "dataset_audit" / "table5_figure5_figure9_pixel_distribution.csv"
    if not (t4_path.exists() and t5_path.exists()):
        print("[skip] dataset_audit CSVs not found. Run `python dataset_audit.py` first.")
        return

    t4 = pd.read_csv(t4_path)
    t5 = pd.read_csv(t5_path)
    t5_cls = t5[t5["level"] == "class"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bars0 = axes[0].bar(t4["class_name"].astype(str), t4["images_containing_class (multi-label)"], color="#2b5c8f")
    axes[0].set_title("Dataset Characteristics: Images per Class")
    axes[0].set_ylabel("Number of Images")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(True, axis="y", alpha=0.3)
    for b in bars0:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h, f"{int(h)}", ha="center", va="bottom", fontsize=8)

    bars1 = axes[1].bar(t5_cls["name"].astype(str), t5_cls["foreground_pct"], color="#d95f02")
    axes[1].set_title("Foreground Pixel Percentage per Class")
    axes[1].set_ylabel("Foreground Pixels (%)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(True, axis="y", alpha=0.3)
    for b in bars1:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    out_file = FIG_DIR / "1_dataset_characteristics.jpg"
    plt.savefig(out_file, format="jpeg", dpi=300)
    plt.close(fig)
    print(f"[saved] {out_file}")


def plot_dataset_splitting():
    split_path = OUT_ROOT / "dataset_audit" / "split_composition.csv"
    if not split_path.exists():
        print("[skip] split_composition.csv not found. Run `python dataset_audit.py` first.")
        return

    sp = pd.read_csv(split_path)
    order = [s for s in ["train", "val", "test"] if s in sp["split"].unique()]
    piv_img = sp.pivot(index="split", columns="category", values="images").reindex(order).fillna(0)
    piv_grp = sp.pivot(index="split", columns="category", values="groups_split_unit").reindex(order).fillna(0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    piv_img.plot(kind="bar", ax=axes[0], rot=0, color=["#1b9e77", "#7570b3"])
    axes[0].set_title("Dataset Splitting: Images per Split")
    axes[0].set_xlabel("Split")
    axes[0].set_ylabel("Image Count")
    axes[0].grid(True, axis="y", alpha=0.3)
    for container in axes[0].containers:
        axes[0].bar_label(container, fontsize=8)

    piv_grp.plot(kind="bar", ax=axes[1], rot=0, color=["#1b9e77", "#7570b3"])
    axes[1].set_title("Dataset Splitting: Slides / Patients per Split")
    axes[1].set_xlabel("Split")
    axes[1].set_ylabel("Slide / Patient Count")
    axes[1].grid(True, axis="y", alpha=0.3)
    for container in axes[1].containers:
        axes[1].bar_label(container, fontsize=8)

    plt.tight_layout()
    out_file = FIG_DIR / "2_dataset_splitting.jpg"
    plt.savefig(out_file, format="jpeg", dpi=300)
    plt.close(fig)
    print(f"[saved] {out_file}")


def find_metric_keys(hist):
    tr_acc = next((k for k in hist if "train" in k.lower() and ("acc" in k.lower() or "dice" in k.lower())), None)
    va_acc = next((k for k in hist if "val" in k.lower() and ("acc" in k.lower() or "dice" in k.lower())), None)
    tr_loss = next((k for k in hist if "train" in k.lower() and "loss" in k.lower()), None)
    va_loss = next((k for k in hist if "val" in k.lower() and "loss" in k.lower()), None)
    return tr_acc, va_acc, tr_loss, va_loss


def plot_individual_and_comparative_curves():
    all_histories = {}
    for display_name, folder in MODELS:
        hist_path = OUT_ROOT / folder / "history_main.json"
        if not hist_path.exists():
            print(f"[skip] {hist_path} not found.")
            continue
        hist = json.loads(hist_path.read_text())
        all_histories[display_name] = hist
        tr_acc, va_acc, tr_loss, va_loss = find_metric_keys(hist)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        if tr_acc and va_acc:
            ep = range(1, len(hist[tr_acc]) + 1)
            axes[0].plot(ep, hist[tr_acc], label=f"Train ({tr_acc})", lw=2)
            axes[0].plot(ep, hist[va_acc], label=f"Val ({va_acc})", lw=2)
            axes[0].set_title(f"{display_name}: Training vs Validation Accuracy / Score")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Accuracy / Score")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

        if tr_loss and va_loss:
            ep = range(1, len(hist[tr_loss]) + 1)
            axes[1].plot(ep, hist[tr_loss], label="Training Loss", lw=2)
            axes[1].plot(ep, hist[va_loss], label="Validation Loss", lw=2)
            axes[1].set_title(f"{display_name}: Training vs Validation Loss")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("Loss")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        out_file = FIG_DIR / f"3_curves_{folder}.jpg"
        plt.savefig(out_file, format="jpeg", dpi=300)
        plt.close(fig)
        print(f"[saved] {out_file}")

    if all_histories:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for display_name, hist in all_histories.items():
            _, va_acc, _, va_loss = find_metric_keys(hist)
            if va_acc:
                axes[0].plot(range(1, len(hist[va_acc]) + 1), hist[va_acc], label=display_name, lw=2)
            if va_loss:
                axes[1].plot(range(1, len(hist[va_loss]) + 1), hist[va_loss], label=display_name, lw=2)

        axes[0].set_title("Comparative Analysis: Validation Accuracy / Score Curves")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Validation Accuracy / Score")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].set_title("Comparative Analysis: Validation Loss Curves")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Validation Loss")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        out_file = FIG_DIR / "4a_comparative_models_curves.jpg"
        plt.savefig(out_file, format="jpeg", dpi=300)
        plt.close(fig)
        print(f"[saved] {out_file}")


def plot_comparative_bar():
    comp_rows = []
    for display_name, folder in MODELS:
        rep_path = OUT_ROOT / folder / "report_main_test.json"
        if not rep_path.exists():
            continue
        rep = json.loads(rep_path.read_text())
        comp_rows.append({
            "Model": display_name,
            "Dice": rep["dice"][0],
            "IoU": rep["iou"][0],
            "Accuracy": rep["accuracy"][0],
            "F1 (Macro)": rep["f1_macro"][0],
            "ROC-AUC": rep["roc_auc"],
        })

    if not comp_rows:
        print("[skip] No report_main_test.json files found yet.")
        return

    cdf = pd.DataFrame(comp_rows)
    metrics = ["Dice", "IoU", "Accuracy", "F1 (Macro)", "ROC-AUC"]
    x = np.arange(len(cdf))
    width = 0.15

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, m in enumerate(metrics):
        bars = ax.bar(x + (i - 2) * width, cdf[m], width, label=m)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(cdf["Model"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Test Set Score")
    ax.set_title("Comparative Analysis of All Models (Bar Graph)")
    ax.legend(ncol=5, loc="upper center")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_file = FIG_DIR / "4b_comparative_models_bar.jpg"
    plt.savefig(out_file, format="jpeg", dpi=300)
    plt.close(fig)
    print(f"[saved] {out_file}")


def main():
    plot_dataset_characteristics()
    plot_dataset_splitting()
    plot_individual_and_comparative_curves()
    plot_comparative_bar()
    print(f"Done. Check JPEG files in: {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()

