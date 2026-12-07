#!/usr/bin/env python
"""Redraws Figure 5, Figure 7 (flowchart) and Figure 9 from the audit files, so figures and tables can never disagree.

    python dataset_audit.py            # first
    python make_data_figures.py        # -> outputs/dataset_audit/figure5_*.png, figure7_*.png, figure9_*.png
Figures are original (generated from your own data) -> no reproduction permission needed.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ganglion import config as C


def stacked(df, title, path, note):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = range(len(df))
    ax.bar(x, df["foreground_pixels"] / 1e6, label="Foreground (expert polygons)")
    ax.bar(x, (df["total_pixels"] - df["foreground_pixels"]) / 1e6, bottom=df["foreground_pixels"] / 1e6, label="Background")
    ax.set_xticks(list(x)); ax.set_xticklabels([f"{n}\n(n={i} images)" for n, i in zip(df["name"], df["images"])], fontsize=8)
    ax.set_ylabel("Pixels (millions)"); ax.set_title(title); ax.legend()
    for i, r in enumerate(df.itertuples()):
        ax.text(i, r.total_pixels / 1e6 * 1.01, f"FG {r.foreground_pct:.2f}%", ha="center", fontsize=8)
    fig.text(0.01, 0.005, note, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(path, dpi=200); plt.close(fig)


def flowchart(flow, path):
    fig, ax = plt.subplots(figsize=(11, 6)); ax.axis("off")
    def box(x, y, t, w=0.26, h=0.13):
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fill=False, lw=1.3)); ax.text(x, y, t, ha="center", va="center", fontsize=8.5)
    def arrow(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->"))
    box(.5, .92, f"{flow['unique_image_files']} image files (640 x 640 px)\nfrom {flow['source_microphotographs']} source microphotographs")
    rc = flow["after_routing"]
    box(.25, .72, f"Diseased: {rc.get('diseased', 0)} images"); box(.75, .72, f"Non-diseased: {rc.get('non_diseased', 0)} images")
    arrow(.5, .855, .25, .785); arrow(.5, .855, .75, .785)
    for i, s in enumerate(("train", "val", "test")):
        xx = .17 + .33 * i
        box(xx, .50, f"{s}\n{flow['split'][s]['images']} images\n{flow['split'][s]['groups']} slides/patients", w=.22, h=.15)
        arrow(.5, .655, xx, .575)
    for xx in (.17, .50, .83):
        ax.plot([xx, xx], [.425, .385], color="black", lw=1.0)
    ax.plot([.17, .83], [.385, .385], color="black", lw=1.0)
    lv = flow["patches_per_level"]
    for i, (k, v) in enumerate(lv.items()):
        xx = .13 + .25 * i
        box(xx, .20, f"{k.replace('_', ' ')}\n{v:,} patches", w=.2, h=.13); arrow(.5, .385, xx, .265)
    ax.text(.5, .05, f"Total multi-scale patches = {flow['total_patches']:,}   (patches inherit the split of their parent image)", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    out = (Path(args.output_dir) if args.output_dir else C.PROJECT_ROOT / "outputs") / "dataset_audit"
    t5 = pd.read_csv(out / "table5_figure5_figure9_pixel_distribution.csv")
    flow = json.loads((out / "figure7_flowchart_numbers.json").read_text())
    note = "Foreground = area covered by expert polygons; a multi-class image contributes once to each class it contains."
    stacked(t5[t5.level == "class"], "Figure 5. Foreground vs background pixels per annotated class", out / "figure5_pixels_by_class.png", note)
    stacked(t5[t5.level == "routed category"], "Figure 9. Foreground vs background pixels per diagnostic category",
            out / "figure9_pixels_by_category.png", f"{flow['unique_image_files']} unique images; union of all polygons of each image.")
    flowchart(flow, out / "figure7_flowchart.png")
    print("written:", *[p.name for p in sorted(out.glob("figure*.png"))])


if __name__ == "__main__":
    main()

