#!/usr/bin/env python
"""YOLOv8-Seg (Ultralytics) on the same 320x320 tiles / same train-val split as Mask R-CNN.

    python train_yolov8.py --smoke               # 1-epoch sanity check
    python train_yolov8.py                       # main run: 100 epochs, horizontal-flip only (like Mask R-CNN)
    python train_yolov8.py --ablation            # baseline / +CLAHE / +augmentation / +both (reported on the TEST split)
    python train_yolov8.py --weights yolov8s-seg.pt --epochs 100
    python train_yolov8.py --resume

Ultralytics' own heavy augmentations (mosaic, HSV, rotation, scale ...) are OFF
so the comparison with Mask R-CNN is architecture-vs-architecture. Results -> outputs/yolov8/
"""
import argparse
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from ganglion import config as C
from ganglion import data as D
from ganglion import metrics as M
from ganglion.config import tqdm


def reconstruct_gt(label_path: Path, size: int):
    """Merged ground-truth mask + class id of a tile, rebuilt from its YOLO label file."""
    lines = [l.split() for l in Path(label_path).read_text().splitlines() if l.strip()]
    if not lines:
        return None, None
    mask = np.zeros((size, size), dtype=np.uint8)
    for parts in lines:
        xy = np.asarray(parts[1:], dtype=np.float64).reshape(-1, 2) * size
        cv2.fillPoly(mask, [np.round(xy).astype(np.int32)], 1)
    return mask, int(lines[0][0])


def evaluate_yolo(model, image_dir: Path, label_dir: Path, size: int, device, group_of: dict, conf=0.5, chunk=32):
    """Pixel level: merged-instance Dice/IoU per tile; tile level: score-weighted vote (same protocol as Mask R-CNN);
    region level: predicted boxes vs boxes of the ground-truth connected regions (IoU>=0.5)."""
    files = sorted(Path(image_dir).glob("*.png"))
    res = M.new_result()
    res["groups"] = []
    for s in tqdm(range(0, len(files), chunk), desc="Evaluating", leave=False):
        batch = files[s:s + chunk]
        results = model.predict([str(f) for f in batch], imgsz=size, conf=conf, device=device, verbose=False)
        for f, r in zip(batch, results):
            gt, gt_class = reconstruct_gt(Path(label_dir) / (f.stem + ".txt"), size)
            if gt is None:
                continue
            pred = np.zeros((size, size), dtype=np.uint8)
            labels, scores = [], []
            pboxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) > 0 else np.zeros((0, 4))
            if r.masks is not None and len(r.boxes) > 0:
                for m, c, sc in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                                    r.boxes.conf.cpu().numpy()):
                    if m.shape != (size, size):
                        m = cv2.resize(m.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
                    pred = np.maximum(pred, (m > 0.5).astype(np.uint8))
                    labels.append(int(c)); scores.append(float(sc))
            lab, p_non = M.vote_label(labels, scores)
            if lab is None:
                lab = 1 - gt_class                       # nothing detected -> counted as a miss
            d, i = M.dice_iou_from_masks(pred, gt)
            M.add_detection(res, pboxes, r.boxes.conf.cpu().numpy() if len(r.boxes) > 0 else [], D.boxes_from_mask(gt))
            res["groups"].append(group_of[f.stem])
            res["per_sample_dice"].append(d); res["per_sample_iou"].append(i)
            res["y_true"].append(gt_class); res["y_pred"].append(lab); res["y_prob"].append(p_non)
    return res


def save_prediction_grid(model, image_dir, label_dir, path, size, device, n=4, conf=0.5):
    files = sorted(Path(image_dir).glob("*.png"))
    picks = random.Random(0).sample(files, min(n, len(files)))
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 4 * len(picks)), squeeze=False)
    for r, f in enumerate(picks):
        gt, _ = reconstruct_gt(Path(label_dir) / (f.stem + ".txt"), size)
        img = D.read_rgb(f)
        res = model.predict(str(f), imgsz=size, conf=conf, device=device, verbose=False)[0]
        pred, n_inst = np.zeros((size, size), dtype=np.uint8), 0
        if res.masks is not None:
            n_inst = res.masks.data.shape[0]
            for m in res.masks.data.cpu().numpy():
                if m.shape != (size, size):
                    m = cv2.resize(m.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
                pred = np.maximum(pred, (m > 0.5).astype(np.uint8))
        axes[r, 0].imshow(img); axes[r, 0].set_title("Tile")
        axes[r, 1].imshow(gt, cmap="gray"); axes[r, 1].set_title("Ground truth")
        axes[r, 2].imshow(img); axes[r, 2].imshow(pred, cmap="Reds", alpha=0.5)
        axes[r, 2].set_title(f"Prediction ({n_inst} instances)")
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def train_yolo(args, data_yaml, out_dir, name, fliplr, epochs, patience, device, resume=False):
    """Returns the path of best.pt."""
    last = Path(out_dir) / name / "weights" / "last.pt"
    if resume and last.exists():
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        if resume:
            print(f"[{name}] no checkpoint at {last}; starting fresh")
        C.seed_everything(args.seed)
        model = YOLO(args.weights)
        model.train(
            data=str(data_yaml), epochs=epochs, imgsz=args.tile, batch=args.batch_size, device=device,
            workers=args.workers, seed=args.seed, project=str(Path(out_dir).resolve()), name=name, exist_ok=True,
            patience=patience, optimizer="SGD", lr0=args.lr, momentum=0.9, weight_decay=5e-4,
            fliplr=fliplr, flipud=0.0, mosaic=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
            degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
            plots=not args.no_plots, verbose=False,
        )
    best = Path(getattr(model.trainer, "best", "") or Path(out_dir) / name / "weights" / "best.pt")
    if not best.exists():
        best = Path(out_dir).resolve() / name / "weights" / "best.pt"
    return best


def ultralytics_val(best_model, data_yaml, args, device, out_dir, tag, split="test"):
    v = best_model.val(data=str(data_yaml), imgsz=args.tile, device=device, split=split,
                       workers=args.workers, plots=False, verbose=False)   # default low conf -> proper mAP
    out = {"box": {"precision": float(v.box.mp), "recall": float(v.box.mr), "mAP50": float(v.box.map50), "mAP50-95": float(v.box.map)},
           "mask": {"precision": float(v.seg.mp), "recall": float(v.seg.mr), "mAP50": float(v.seg.map50), "mAP50-95": float(v.seg.map)}}
    print(f"\nUltralytics metrics on the {split.upper()} split (conf=0.001, standard for mAP):")
    for k, d in out.items():
        print(f"  {k:4s} -- P {d['precision']:.4f} | R {d['recall']:.4f} | mAP50 {d['mAP50']:.4f} | mAP50-95 {d['mAP50-95']:.4f}")
    M.save_json(out, Path(out_dir) / f"ultralytics_val_{tag}.json")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p)
    g = p.add_argument_group("YOLOv8-seg")
    g.add_argument("--tile", type=int, default=320)
    g.add_argument("--stride", type=int, default=240)
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--batch-size", type=int, default=16)
    g.add_argument("--lr", type=float, default=0.005)
    g.add_argument("--patience", type=int, default=15)
    g.add_argument("--weights", default="yolov8n-seg.pt", help="yolov8n/s/m/l-seg.pt (downloaded on first use)")
    g.add_argument("--clahe", action="store_true", help="main run: train on CLAHE tiles")
    g.add_argument("--no-aug", action="store_true", help="main run: disable horizontal flip")
    g.add_argument("--no-plots", action="store_true", help="skip Ultralytics training plots (useful offline)")
    return p.parse_args()


def main():
    args = parse_args()
    ws = C.make_workspace(args.data_root, args.work_dir, args.output_dir)
    device = 0 if C.resolve_device(args.device) == "cuda" else "cpu"
    C.seed_everything(args.seed)
    out_dir = ws.output_dir / "yolov8"
    M.save_run_config(out_dir, args, "ablation" if args.ablation else "main")
    epochs = 1 if args.smoke else args.epochs
    if args.smoke:
        args.workers, args.batch_size = 0, 4

    split = D.build_split_index(ws, **C.split_kwargs(args))
    tiles = D.generate_tiles(ws, split, args.tile, args.stride, force=args.force_prepare)
    root = D.tiles_root(ws, args.tile, args.stride)
    tiles, instances = D.attach_instances(root, tiles, force=args.force_prepare)
    tiles = tiles.merge(split[["image_name", "group_id"]].drop_duplicates(), on="image_name", how="left")
    if args.smoke:
        parts = [D.subsample(tiles[tiles.split == s], n, args.seed) for s, n in (("train", 64), ("val", 32), ("test", 32))]
        tiles = pd.concat(parts, ignore_index=True)
        out_dir = out_dir / "_smoke"
    has_test = (tiles.split == "test").any()
    if not has_test:
        print("WARNING: no test split (--test-fraction 0) -> reporting on the VALIDATION split (optimistic).")
    report_split = "test" if has_test else "val"
    group_of = dict(zip(tiles["tile_id"], tiles["group_id"]))
    print(f"device={device} | tiles: " + " ".join(f"{s}={(tiles.split == s).sum()}" for s in ("train", "val", "test"))
          + f" | slides: " + "/".join(str(tiles[tiles.split == s].group_id.nunique()) for s in ("train", "val", "test")))

    def dataset(clahe):
        name = f"yolo_seg_{args.tile}_s{args.stride}" + ("_clahe" if clahe else "") + ("_smoke" if args.smoke else "")
        yaml_path = D.export_yolo_dataset(root, tiles, instances, ws.work_dir / name, args.tile,
                                          use_clahe=clahe, force=args.force_prepare)
        return yaml_path, yaml_path.parent / "images", yaml_path.parent / "labels"

    def run(tag, clahe, aug, resume=False):
        yaml_path, img_root, lbl_root = dataset(clahe)
        name = f"yolov8_seg_{args.tile}_{tag}"
        best_path = train_yolo(args, yaml_path, out_dir, name, 0.5 if aug else 0.0, epochs,
                               args.patience if tag == "main" else epochs + 1, device, resume)
        best = YOLO(str(best_path))
        res_val = evaluate_yolo(best, img_root / "val", lbl_root / "val", args.tile, device, group_of)
        res_rep = res_val if report_split == "val" else evaluate_yolo(best, img_root / "test", lbl_root / "test", args.tile, device, group_of)
        M.save_report(f"YOLOv8-Seg [{tag}] -- VALIDATION split", res_val, out_dir, tag + "_val")
        M.save_report(f"YOLOv8-Seg [{tag}] -- {report_split.upper()} split (reported)", res_rep, out_dir, tag + "_test")
        return best, yaml_path, img_root / report_split, lbl_root / report_split, res_rep

    if not args.ablation:
        best, yaml_path, img_rep, lbl_rep, _res = run("main", args.clahe, not args.no_aug, args.resume)
        ultralytics_val(best, yaml_path, args, device, out_dir, "main_test", report_split)
        save_prediction_grid(best, img_rep, lbl_rep, out_dir / "vis" / "main_final.png", args.tile, device)
    else:
        runs = []
        for arm in args.arms:
            clahe, aug = C.ARM_FLAGS[arm]
            runs.append({"config": arm, "res": run(f"arm_{arm}", clahe, aug)[-1]})
        M.ablation_summary(runs, out_dir, name="ablation_test")
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()

