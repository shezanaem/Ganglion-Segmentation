#!/usr/bin/env python
"""Reproducible dataset audit -> every number of the Data Profile (Tables 4-6, Figures 5/7/9) in one place.

    python dataset_audit.py                               # counts, tables, split composition, anonymised manifest
    python dataset_audit.py --write-patient-template      # also writes patient_map_template.csv to fill in
    python dataset_audit.py --patient-map patient_map.csv # patient-level split composition

Nothing in the dataset is modified: the script only READS images / labels and writes to outputs/dataset_audit/.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ganglion import config as C
from ganglion import data as D
from ganglion.config import tqdm
from ganglion.metrics import save_json

PATCH_LEVELS = {1: 64, 2: 128, 3: 320, 4: 640}      # same levels as Table 6 of the manuscript
GENERIC_PREFIX = re.compile(r"^(GANGLION|GANGLIOJN)-CELLS", re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    ap.add_argument("--write-patient-template", action="store_true")
    args = ap.parse_args()
    ws = C.make_workspace(args.data_root, args.work_dir, args.output_dir)
    out = ws.output_dir / "dataset_audit"
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in ws.image_dir.iterdir() if p.suffix.lower() in D.IMG_EXTS)
    rows, cls_fg, cls_tot, cls_imgs = [], Counter(), Counter(), Counter()
    cat_fg, cat_tot = Counter(), Counter()
    sizes = Counter()
    for f in tqdm(files, desc="Auditing"):
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        sizes[(w, h)] += 1
        polys = D.read_polygons(ws.label_dir / (f.stem + ".txt"))
        ids = sorted({c for c, _ in polys})
        n_box_rows = sum(1 for l in (ws.label_dir / (f.stem + ".txt")).read_text().splitlines() if len(l.split()) == 5)
        cat = D.route_category(set(ids), args.mixed_policy)
        for c in ids:
            m = D.polygons_to_mask([q for q in polys if q[0] == c], w, h, 1)
            cls_fg[c] += int(m.sum()); cls_tot[c] += h * w; cls_imgs[c] += 1
        allm = D.polygons_to_mask(polys, w, h, 1)
        if cat:
            cat_fg[cat] += int(allm.sum()); cat_tot[cat] += h * w
        rows.append({"image_name": f.name, "source_id": D.source_id(f.name), "width": w, "height": h,
                     "classes": ids, "n_classes": len(ids), "category": cat, "n_polygons": len(polys),
                     "n_box_rows": n_box_rows, "fg_fraction": float(allm.mean()),
                     **{f"patches_L{k}": (h // s) * (w // s) for k, s in PATCH_LEVELS.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image_audit.csv", index=False)

    # ---------------- count reconciliation -------------------------------------------------
    n_files, n_src = len(df), df["source_id"].nunique()
    per_class = {int(c): int(n) for c, n in sorted(cls_imgs.items())}
    versions = df.groupby("source_id").size()
    recon = {
        "unique_image_files": n_files,
        "unique_source_microphotographs": int(n_src),
        "versions_per_source": {int(k): int(v) for k, v in versions.value_counts().sort_index().items()},
        "image_size_counts": {f"{w}x{h}": int(n) for (w, h), n in sizes.items()},
        "per_class_image_counts_(multi-label)": per_class,
        "sum_over_classes_incl_class0": int(sum(per_class.values())),
        "sum_over_classes_excl_class0": int(sum(v for k, v in per_class.items() if k != 0)),
        "files_with_more_than_one_class": int((df.n_classes > 1).sum()),
        "files_with_box_rows_(class cx cy w h)": int((df.n_box_rows > 0).sum()),
        "files_without_any_valid_annotation": int((df.n_polygons == 0).sum()),
        "unique_files_by_routed_category": {k: int(v) for k, v in df["category"].value_counts(dropna=False).items()},
    }
    recon["explanation"] = (
        f"{recon['sum_over_classes_incl_class0']} = sum of the per-class image counts INCLUDING class '0' and counting multi-class "
        f"files once per class (the '989' of Table 4); {recon['sum_over_classes_excl_class0']} = the same sum without class '0' "
        f"(the '986' of Figure 5); {n_files} = unique image files (the '955' of Table 6 / Figure 9: 955 x 100 = 95,500 level-1 patches). "
        f"The {n_files} files originate from only {n_src} distinct source microphotographs (each exported in up to 3 photometrically "
        f"augmented versions), and the files carry no patient identifier.")
    save_json(recon, out / "counts_reconciliation.json")
    print("\n" + "=" * 78 + "\nCOUNT RECONCILIATION\n" + "=" * 78)
    for k, v in recon.items():
        print(f"{k}: {v}")

    # ---------------- Table 4 -----------------------------------------------------------------
    excl = df[df.n_classes == 1]["classes"].map(lambda l: l[0]).value_counts()
    t4 = pd.DataFrame([{
        "class_id": c, "class_name": D.CLASS_NAMES.get(c, "?"),
        "images_containing_class (multi-label)": cls_imgs[c],
        "images_with_only_this_class": int(excl.get(c, 0)),
        "pct_of_unique_files": round(100 * cls_imgs[c] / n_files, 1),
        "routed_to": "diseased" if c in D.DISEASED_IDS else ("non_diseased" if c in D.NON_DISEASED_IDS else "(none)")}
        for c in sorted(cls_imgs)])
    t4.to_csv(out / "table4_class_distribution.csv", index=False)

    # ---------------- Table 5 / Figures 5 and 9 ---------------------------------------------------
    t5 = [{"level": "class", "name": f"{c} {D.CLASS_NAMES.get(c, '')}", "images": cls_imgs[c], "total_pixels": cls_tot[c],
           "foreground_pixels": cls_fg[c], "foreground_pct": round(100 * cls_fg[c] / cls_tot[c], 2),
           "background_pct": round(100 - 100 * cls_fg[c] / cls_tot[c], 2)} for c in sorted(cls_fg)]
    t5 += [{"level": "routed category", "name": k, "images": int((df.category == k).sum()), "total_pixels": cat_tot[k],
            "foreground_pixels": cat_fg[k], "foreground_pct": round(100 * cat_fg[k] / cat_tot[k], 2),
            "background_pct": round(100 - 100 * cat_fg[k] / cat_tot[k], 2)} for k in sorted(cat_fg)]
    pd.DataFrame(t5).to_csv(out / "table5_figure5_figure9_pixel_distribution.csv", index=False)

    # ---------------- split composition + Table 6 ---------------------------------------------------
    split = D.build_split_index(ws, **C.split_kwargs(args), verbose=True)
    m = df.merge(split[["image_name", "group_id", "split"]], on="image_name", how="left")
    comp = (m.dropna(subset=["split"]).groupby(["split", "category"])
              .agg(images=("image_name", "count"), source_microphotographs=("source_id", "nunique"),
                   groups_split_unit=("group_id", "nunique"), **{f"patches_L{k}": (f"patches_L{k}", "sum") for k in PATCH_LEVELS})
              .reset_index())
    comp.to_csv(out / "split_composition.csv", index=False)
    t6 = pd.DataFrame([{"patch_level": k, "patch_size_px": f"{s} x {s}",
                        "patches_per_640x640_image": int((640 // s) ** 2), "number_of_patches": int(df[f"patches_L{k}"].sum())}
                       for k, s in PATCH_LEVELS.items()])
    t6.loc[len(t6)] = ["total", "", "", int(t6["number_of_patches"].sum())]
    t6.to_csv(out / "table6_patch_counts.csv", index=False)
    flow = {"unique_image_files": n_files, "source_microphotographs": int(n_src),
            "after_routing": {k: int(v) for k, v in df["category"].value_counts().items()},
            "split": {s: {"images": int((m.split == s).sum()), "groups": int(m[m.split == s].group_id.nunique())}
                      for s in ("train", "val", "test")},
            "patches_per_level": {f"L{k}_{s}px": int(df[f"patches_L{k}"].sum()) for k, s in PATCH_LEVELS.items()},
            "total_patches": int(sum(df[f"patches_L{k}"].sum() for k in PATCH_LEVELS))}
    save_json(flow, out / "figure7_flowchart_numbers.json")
    print("\nTable 4:\n", t4.to_string(index=False), "\n\nTable 5 (foreground = expert polygons):\n",
          pd.DataFrame(t5).to_string(index=False), "\n\nTable 6 (counts only; storage MB must be measured on the released files):\n",
          t6.to_string(index=False), "\n\nSplit composition:\n", comp.to_string(index=False))
    print("\nFlowchart numbers:", flow)

    # ---------------- releasable manifest + privacy -----------------------------------------------
    D.export_manifest(split, out / "split_manifest_ANONYMISED.csv", anonymize=True,
                      private_map_path=out / "PRIVATE_do_not_release" / "id_lookup.csv")
    names = sorted({s for s in df.source_id if not GENERIC_PREFIX.match(s)})
    if names:
        print("\nPRIVACY CHECK: source file names that do not follow the generic 'GANGLION-CELLS-n' pattern and may contain "
              f"personal names ({len(names)} slides), e.g. {names[:6]}.\n"
              "  -> confirm they are NOT patient names; the released manifest uses anonymised IMG-/SLIDE-/GROUP- codes.")
    if args.write_patient_template:
        tmpl = (df.groupby("source_id").agg(n_image_files=("image_name", "count"), category=("category", "first")).reset_index())
        tmpl.insert(1, "patient_id", "")
        tmpl.to_csv(out / "patient_map_template.csv", index=False)
        print(f"\nFill the 'patient_id' column of {out / 'patient_map_template.csv'} (from the hospital registry), "
              "then run the training scripts with --patient-map <file> for a PATIENT-level split.")
    print(f"\nAll audit files are in: {out}")


if __name__ == "__main__":
    main()

