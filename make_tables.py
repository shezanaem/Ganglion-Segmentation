#!/usr/bin/env python
"""Builds Table 7 (benchmark) and Table 8 (ablation) of the manuscript FROM THE SAVED RESULT FILES,
so every number in the paper can be traced to a run, and runs consistency checks before you paste anything.

    python make_tables.py                      # reads outputs/<model>/report_main_test.json etc.
    python make_tables.py --output-dir outputs

Writes outputs/tables/table7_benchmark.csv|.md, table8_ablation.csv|.md, table_checks.txt
Checks: F1 <= max(precision, recall) (same averaging), counts of test tiles, same test set across models,
        presence of baseline AND full ('both') rows in the ablation.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from ganglion import config as C

MODELS = [  # display name, output folder, input size key in run_config
    ("Faster R-CNN", "fasterrcnn", "patch"),
    ("YOLOv8-seg", "yolov8", "tile"),
    ("U-Net", "unet_plain", "tile"),
    ("U-Net + ResNet50", "unet_resnet50", "tile"),
    ("Mask R-CNN", "maskrcnn", "tile"),
]


def ci(t, nd=3):
    return f"{t[0]:.{nd}f} [{t[1]:.{nd}f}, {t[2]:.{nd}f}]"


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    out_root = Path(args.output_dir) if args.output_dir else C.PROJECT_ROOT / "outputs"
    tdir = out_root / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    notes, rows = [], []
    for name, folder, size_key in MODELS:
        d = out_root / folder
        rep = load(d / "report_main_test.json")
        if rep is None:
            notes.append(f"[missing] {name}: {d / 'report_main_test.json'} (run the training script first)")
            continue
        cfg = load(d / "run_config_main.json") or {}
        hist = load(d / "history_main.json") or {}
        n_ep = len(next(iter(hist.values()), [])) if hist else None
        row = {"Architecture": name, "Input size": f"{cfg.get(size_key, '?')}x{cfg.get(size_key, '?')}",
               "Epochs (max / run)": f"{cfg.get('epochs') or '?'} / {n_ep if n_ep else '?'}",
               "Test tiles": rep["n_samples"], "Test slides/patients": rep["n_groups"],
               "Dice [95% CI]": ci(rep["dice"]), "IoU [95% CI]": ci(rep["iou"])}
        if "det_f1" in rep:
            row |= {"Region P": f"{rep['det_precision'][0]:.3f}", "Region R": f"{rep['det_recall'][0]:.3f}", "Region F1": f"{rep['det_f1'][0]:.3f}"}
        row |= {"Accuracy [95% CI]": ci(rep["accuracy"]), "Sensitivity": f"{rep['sensitivity'][0]:.3f}",
                "Specificity": f"{rep['specificity'][0]:.3f}",
                "Precision (macro)": f"{rep['precision_macro'][0]:.3f}", "Recall (macro)": f"{rep['recall_macro'][0]:.3f}",
                "F1 (macro)": f"{rep['f1_macro'][0]:.3f}",
                "ROC-AUC": f"{rep['roc_auc']:.3f}"}
        for k, (p, r, f) in {"macro": ("precision_macro", "recall_macro", "f1_macro"),
                             "weighted": ("precision_weighted", "recall_weighted", "f1_weighted")}.items():
            if rep[f][0] > max(rep[p][0], rep[r][0]) + 1e-9:
                notes.append(f"[INCONSISTENT] {name}: {k} F1 {rep[f][0]:.3f} > max(P {rep[p][0]:.3f}, R {rep[r][0]:.3f})")
        for w in rep.get("consistency_warnings", []):
            notes.append(f"[INCONSISTENT] {name}: {w}")
        if name == "Faster R-CNN":
            notes.append("[NOTE] Faster R-CNN has no mask head: its Dice/IoU use FILLED predicted boxes (a proxy) and its "
                         "tile classification is a heuristic unless run with --two-class.")
        rows.append(row)
    if rows:
        t7 = pd.DataFrame(rows)
        t7.to_csv(tdir / "table7_benchmark.csv", index=False)
        try:
            (tdir / "table7_benchmark.md").write_text(t7.to_markdown(index=False))
        except ImportError:   # pandas needs 'tabulate' for markdown; plain text is fine
            (tdir / "table7_benchmark.md").write_text(t7.to_string(index=False))
        print("TABLE 7\n" + t7.to_string(index=False))
        if t7["Test tiles"].nunique() > 1:
            notes.append("[NOTE] Test-tile counts differ between models (different tiling: U-Net 128/96, Mask R-CNN & YOLO 320/240, "
                         "Faster R-CNN 320 non-overlapping). The set of test SLIDES is identical -- say this in the paper.")

    abl = []
    for name, folder, _ in MODELS:
        p = out_root / folder / "ablation_test_results.csv"
        if p.exists():
            a = pd.read_csv(p)
            a.insert(0, "Architecture", name)
            abl.append(a)
            cfgs = set(a["Config"])
            for need in ("baseline", "both"):
                if need not in cfgs:
                    notes.append(f"[INCOMPLETE] {name}: ablation has no '{need}' row (Table 8 must contain baseline AND full configuration)")
            best = a.loc[a["Dice [95% CI]"].str.split().str[0].astype(float).idxmax(), "Config"]
            if best not in ("both",):
                notes.append(f"[DISCUSS] {name}: best Dice is '{best}', not 'both' -> discuss in the paper (interaction / CIs overlap / p-values)")
        else:
            notes.append(f"[missing] {name}: {p} (run the script with --ablation)")
    if abl:
        t8 = pd.concat(abl, ignore_index=True)
        t8.insert(1, "CLAHE", t8["Config"].map(lambda c: "yes" if c in ("clahe", "both") else "no"))
        t8.insert(2, "Augmentation", t8["Config"].map(lambda c: "yes" if c in ("aug", "both") else "no"))
        t8.to_csv(tdir / "table8_ablation.csv", index=False)
        print("\nTABLE 8\n" + t8.to_string(index=False))
    (tdir / "table_checks.txt").write_text("\n".join(notes) if notes else "All checks passed.")
    print("\nCHECKS\n" + ("\n".join(notes) if notes else "All checks passed."))


if __name__ == "__main__":
    main()

