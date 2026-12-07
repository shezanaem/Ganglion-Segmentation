#!/usr/bin/env python
"""Inter-observer agreement between two annotators (reviewers asked for it).

STEP 1 - pick a subset for the second pathologist (one image per slide, stratified, images only -> blinded):
    python inter_observer_agreement.py --make-subset 40
    -> outputs/iaa/iaa_subset.csv  and  outputs/iaa/images_for_second_annotator/*.png|jpg
    The second pathologist annotates these images WITHOUT seeing the first annotation (same classes, same tool,
    export in YOLO polygon format = one .txt per image).

STEP 2 - compare:
    python inter_observer_agreement.py --labels-b path/to/second_annotator_txt_folder
    (--labels-a defaults to the dataset's own label folder = annotator A / consensus.)
    -> outputs/iaa/iaa_report.json, per_image_iaa.csv, disagreements.csv, iaa_summary.md

Reported (all with 95% bootstrap CI over images):
  * pixel level      : Dice and IoU between the two annotators' foreground masks; Cohen's kappa foreground/background
                       and 5-class (background + 4 classes) pixel kappa
  * region level     : precision / recall / F1 of annotator B against A (greedy matching of instances, mask IoU >= 0.5)
  * image level      : Cohen's kappa for the diseased / non-diseased category
Disagreements (Dice < 0.70 or category mismatch) are listed so a third senior pathologist can adjudicate them.
Nothing in the original dataset is modified.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ganglion import config as C
from ganglion import data as D
from ganglion import metrics as M

N_CLASS_MAP = 5   # background + classes 1..4 (class 0 is merged into 'background' for the kappa map)


def landis_koch(k: float) -> str:
    if np.isnan(k):
        return "n/a"
    return ("poor" if k <= 0 else "slight" if k <= 0.20 else "fair" if k <= 0.40 else "moderate" if k <= 0.60
            else "substantial" if k <= 0.80 else "almost perfect")


def kappa_from_matrix(cm: np.ndarray) -> float:
    n = cm.sum()
    if n == 0:
        return float("nan")
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / (n * n)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def label_map(polys, size_wh, classes_to_keep=(1, 2, 3, 4)) -> np.ndarray:
    w, h = size_wh
    lm = np.zeros((h, w), dtype=np.uint8)
    for c in classes_to_keep:
        m = D.polygons_to_mask([q for q in polys if q[0] == c], w, h, 1)
        lm[m > 0] = c
    return lm


def match_instances(polys_a, polys_b, size_wh, thr=0.5):
    """Greedy one-to-one matching by mask IoU. Returns (tp, fp, fn) of B against A."""
    w, h = size_wh
    ma = [D.polygons_to_mask([p], w, h, 1) > 0 for p in polys_a]
    mb = [D.polygons_to_mask([p], w, h, 1) > 0 for p in polys_b]
    if not ma or not mb:
        return 0, len(mb), len(ma)
    iou = np.zeros((len(ma), len(mb)))
    for i, a in enumerate(ma):
        for j, b in enumerate(mb):
            inter = np.logical_and(a, b).sum()
            if inter:
                iou[i, j] = inter / np.logical_or(a, b).sum()
    tp = 0
    used_a, used_b = set(), set()
    for idx in np.dstack(np.unravel_index(np.argsort(-iou, axis=None), iou.shape))[0]:
        i, j = int(idx[0]), int(idx[1])
        if iou[i, j] < thr:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j); tp += 1
    return tp, len(mb) - tp, len(ma) - tp


def make_subset(ws, n, seed, out):
    split = D.build_split_index(ws, mixed_policy="diseased", seed=seed, val_fraction=0.15, test_fraction=0.15, verbose=False)
    rng = np.random.default_rng(seed)
    one_per_slide = split.sort_values("image_name").groupby("source_id").head(1)
    picks = []
    for cat, sub in one_per_slide.groupby("category"):
        k = max(1, round(n * len(sub) / len(one_per_slide)))
        picks.append(sub.iloc[rng.permutation(len(sub))[:k]])
    sel = pd.concat(picks).sort_values("image_name")
    img_dir = out / "images_for_second_annotator"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in sel["image_name"]:
        shutil.copy2(ws.image_dir / name, img_dir / name)
    sel[["image_name", "source_id", "category", "split"]].to_csv(out / "iaa_subset.csv", index=False)
    print(f"{len(sel)} images ({sel.category.value_counts().to_dict()}) copied to {img_dir}\n"
          f"List: {out / 'iaa_subset.csv'}\nGive ONLY the images to the second annotator (blinded).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--make-subset", type=int, default=0, metavar="N", help="select N images for the second annotator")
    ap.add_argument("--labels-a", default=None, help="folder of YOLO .txt labels of annotator A (default: dataset labels)")
    ap.add_argument("--labels-b", default=None, help="folder of YOLO .txt labels of annotator B")
    ap.add_argument("--dice-flag", type=float, default=0.70, help="images with Dice below this are listed for adjudication")
    args = ap.parse_args()
    ws = C.make_workspace(args.data_root, args.work_dir, args.output_dir)
    out = ws.output_dir / "iaa"
    out.mkdir(parents=True, exist_ok=True)
    if args.make_subset:
        make_subset(ws, args.make_subset, args.seed, out)
        return
    if not args.labels_b:
        ap.error("give --labels-b <folder> (or use --make-subset N first)")
    dir_a, dir_b = Path(args.labels_a) if args.labels_a else ws.label_dir, Path(args.labels_b)
    files = sorted(p.stem for p in dir_b.glob("*.txt") if (dir_a / (p.stem + ".txt")).exists())
    if not files:
        raise SystemExit(f"No label files with matching names in {dir_a} and {dir_b}")

    import cv2
    rows, cm_fg, cm_cls, cat_pairs = [], [], [], []
    for stem in files:
        img_path = next((q for q in ws.image_dir.glob(stem + ".*")), None)
        if img_path is None:
            print(f"  ! no image for {stem}; skipped")
            continue
        h, w = cv2.imread(str(img_path)).shape[:2]
        pa, pb = D.read_polygons(dir_a / (stem + ".txt")), D.read_polygons(dir_b / (stem + ".txt"))
        fa, fb = D.polygons_to_mask(pa, w, h, 1) > 0, D.polygons_to_mask(pb, w, h, 1) > 0
        dice, iou = M.dice_iou_from_masks(fb, fa)
        la, lb = label_map(pa, (w, h)), label_map(pb, (w, h))
        cm_fg.append(np.bincount(fa.astype(int).ravel() * 2 + fb.astype(int).ravel(), minlength=4).reshape(2, 2))
        cm_cls.append(np.bincount(la.astype(int).ravel() * N_CLASS_MAP + lb.astype(int).ravel(),
                                  minlength=N_CLASS_MAP ** 2).reshape(N_CLASS_MAP, N_CLASS_MAP))
        ca, cb = D.route_category({c for c, _ in pa}), D.route_category({c for c, _ in pb})
        cat_pairs.append((ca, cb))
        tp, fp, fn = match_instances(pa, pb, (w, h))
        rows.append({"image": stem, "source_id": D.source_id(stem), "dice": dice, "iou": iou,
                     "category_A": ca, "category_B": cb, "category_match": ca == cb,
                     "n_instances_A": len(pa), "n_instances_B": len(pb), "tp": tp, "fp": fp, "fn": fn})
    df = pd.DataFrame(rows)
    n = len(df)
    rng = np.random.default_rng(args.seed)
    boots = [rng.integers(0, n, n) for _ in range(M.N_BOOTSTRAP)]

    def ci(fn):
        v = np.array([fn(b) for b in boots])
        v = v[~np.isnan(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2

    cats = ["diseased", "non_diseased"]
    def kappa_cat(idx):
        cm = np.zeros((2, 2))
        for i in idx:
            a, b = cat_pairs[i]
            if a in cats and b in cats:
                cm[cats.index(a), cats.index(b)] += 1
        return kappa_from_matrix(cm)

    def detf1(idx):
        tp, fp, fn = df.tp.values[idx].sum(), df.fp.values[idx].sum(), df.fn.values[idx].sum()
        return M.detection_stats(tp, fp, fn)

    k_fg = kappa_from_matrix(np.sum(cm_fg, axis=0)); k_cls = kappa_from_matrix(np.sum(cm_cls, axis=0))
    k_cat = kappa_cat(range(n)); d_all = detf1(np.arange(n))
    rep = {
        "n_images": n, "n_slides": int(df.source_id.nunique()), "annotator_A": str(dir_a), "annotator_B": str(dir_b),
        "dice": [float(df.dice.mean()), *ci(lambda b: df.dice.values[b].mean())],
        "iou": [float(df.iou.mean()), *ci(lambda b: df.iou.values[b].mean())],
        "kappa_pixel_foreground_vs_background": [k_fg, *ci(lambda b: kappa_from_matrix(np.sum([cm_fg[i] for i in b], axis=0)))],
        "kappa_pixel_5class": [k_cls, *ci(lambda b: kappa_from_matrix(np.sum([cm_cls[i] for i in b], axis=0)))],
        "kappa_image_category": [k_cat, *ci(kappa_cat)],
        "region_precision": [d_all["det_precision"], *ci(lambda b: detf1(b)["det_precision"])],
        "region_recall": [d_all["det_recall"], *ci(lambda b: detf1(b)["det_recall"])],
        "region_f1": [d_all["det_f1"], *ci(lambda b: detf1(b)["det_f1"])],
        "category_agreement_pct": float(100 * df.category_match.mean()),
    }
    rep["interpretation_(Landis & Koch)"] = {k: landis_koch(rep[k][0]) for k in
                                             ("kappa_pixel_foreground_vs_background", "kappa_pixel_5class", "kappa_image_category")}
    M.save_json(rep, out / "iaa_report.json")
    df.to_csv(out / "per_image_iaa.csv", index=False)
    flag = df[(df.dice < args.dice_flag) | (~df.category_match)]
    flag.to_csv(out / "disagreements.csv", index=False)
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    md = (f"Inter-observer agreement on {n} images ({rep['n_slides']} slides); 95% bootstrap CI over images.\n\n"
          f"| Level | Metric | Value |\n|---|---|---|\n"
          f"| Pixel | Dice | {f(rep['dice'])} |\n| Pixel | IoU | {f(rep['iou'])} |\n"
          f"| Pixel | Cohen kappa (foreground/background) | {f(rep['kappa_pixel_foreground_vs_background'])} |\n"
          f"| Pixel | Cohen kappa (5-class map) | {f(rep['kappa_pixel_5class'])} |\n"
          f"| Region (IoU>=0.5) | Precision / Recall / F1 | {rep['region_precision'][0]:.3f} / {rep['region_recall'][0]:.3f} / {f(rep['region_f1'])} |\n"
          f"| Image | Cohen kappa (diseased vs non-diseased) | {f(rep['kappa_image_category'])} |\n"
          f"| Image | Category agreement | {rep['category_agreement_pct']:.1f}% |\n\n"
          f"{len(flag)} image(s) listed in disagreements.csv for adjudication by a third pathologist.\n")
    (out / "iaa_summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

