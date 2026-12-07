#!/usr/bin/env python
"""Builds the 4-level multi-scale patch set of the Data Profile (Table 6) from the UNCHANGED original images.

    python build_multiscale_patches.py                  # manifest + exact counts only (fast, no images written)
    python build_multiscale_patches.py --write-images   # also writes the patches and MEASURES the storage (MB) per level
    python build_multiscale_patches.py --write-images --with-masks --format png

Level 1..4 = 64, 128, 320, 640 px, non-overlapping grid over every 640x640 image
(100 / 25 / 4 / 1 patches per image => 955 images give 95,500 / 23,875 / 3,820 / 955 = 124,150 patches).
Every patch inherits the train/val/test assignment of its parent image, so patches of one slide/patient never
cross splits. The manifest uses anonymised codes (no original file names).

Outputs: outputs/dataset_audit/multiscale_manifest.csv, table6_patch_counts_and_size.csv
         work/multiscale_patches/L<k>_<size>/<split>/<category>/*.png   (only with --write-images)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ganglion import config as C
from ganglion import data as D
from ganglion.config import tqdm

LEVELS = {1: 64, 2: 128, 3: 320, 4: 640}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    ap.add_argument("--write-images", action="store_true")
    ap.add_argument("--with-masks", action="store_true", help="also write the binary mask patch (same name, suffix _mask)")
    ap.add_argument("--format", choices=["png", "jpg"], default="png")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (testing)")
    args = ap.parse_args()
    ws = C.make_workspace(args.data_root, args.work_dir, args.output_dir)
    out = ws.output_dir / "dataset_audit"
    out.mkdir(parents=True, exist_ok=True)
    split = D.build_split_index(ws, **C.split_kwargs(args), verbose=False).sort_values("image_name").reset_index(drop=True)
    codes = D.export_manifest(split, out / "split_manifest_ANONYMISED.csv", anonymize=True)["image_code"].tolist()
    if args.limit:
        split, codes = split.head(args.limit), codes[:args.limit]
    root = ws.work_dir / "multiscale_patches"
    rows, size_bytes = [], {k: 0 for k in LEVELS}
    for r, code in tqdm(list(zip(split.itertuples(index=False), codes)), desc="Multi-scale patches"):
        img = cv2.imread(str(ws.image_dir / r.image_name))
        h, w = img.shape[:2]
        mask = D.polygons_to_mask(D.read_polygons(ws.label_dir / (Path(r.image_name).stem + ".txt")), w, h, 1)
        for lvl, s in LEVELS.items():
            for ri in range(h // s):
                for ci in range(w // s):
                    y, x = ri * s, ci * s
                    fg = float(mask[y:y + s, x:x + s].mean())
                    name = f"{code}_L{lvl}_r{ri}_c{ci}"
                    rows.append({"patch_code": name, "image_code": code, "level": lvl, "size_px": s, "row": ri, "col": ci,
                                 "split": r.split, "category": r.category, "foreground_fraction": round(fg, 5)})
                    if args.write_images:
                        d = root / f"L{lvl}_{s}" / r.split / r.category
                        d.mkdir(parents=True, exist_ok=True)
                        p = d / f"{name}.{args.format}"
                        cv2.imwrite(str(p), img[y:y + s, x:x + s], [cv2.IMWRITE_JPEG_QUALITY, 95] if args.format == "jpg" else [])
                        size_bytes[lvl] += p.stat().st_size
                        if args.with_masks:
                            pm = d / f"{name}_mask.png"
                            cv2.imwrite(str(pm), mask[y:y + s, x:x + s] * 255)
                            size_bytes[lvl] += pm.stat().st_size
    man = pd.DataFrame(rows)
    man.to_csv(out / "multiscale_manifest.csv", index=False)
    t6 = man.groupby(["level", "size_px"]).agg(patches=("patch_code", "count")).reset_index()
    t6["patch_size"] = t6["size_px"].map(lambda s: f"{s} x {s}")
    for sp in ("train", "val", "test"):
        t6[f"patches_{sp}"] = t6["level"].map(man[man.split == sp].groupby("level").size()).fillna(0).astype(int)
    if args.write_images:
        t6["size_MB"] = t6["level"].map(lambda l: round(size_bytes[l] / 1e6, 1))
    t6.loc[len(t6)] = {"level": "total", "patches": int(t6["patches"].sum()), **{f"patches_{s}": int(t6[f"patches_{s}"].sum()) for s in ("train", "val", "test")},
                       **({"size_MB": round(t6["size_MB"].sum(), 1)} if args.write_images else {})}
    t6.to_csv(out / "table6_patch_counts_and_size.csv", index=False)
    print(t6.to_string(index=False))
    if not args.write_images:
        print("\n(storage size not measured: re-run with --write-images to fill Table 6 'Dataset Size (MB)' from the real files)")


if __name__ == "__main__":
    main()

