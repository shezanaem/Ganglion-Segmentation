#!/usr/bin/env python
"""Faster R-CNN (ResNet-50 FPN, COCO-pretrained) on 320x320 non-overlapping patches.

    python train_fasterrcnn.py --smoke           # 1-epoch sanity check
    python train_fasterrcnn.py                   # main run (no CLAHE, no augmentation), 50 epochs
    python train_fasterrcnn.py --ablation        # baseline / +CLAHE / +augmentation / +both (reported on the TEST split)
    python train_fasterrcnn.py --two-class       # detector predicts diseased / non-diseased directly
    python train_fasterrcnn.py --resume

Faster R-CNN has no mask head, so Dice/IoU are computed from the predicted boxes
filled solid. That is a proxy: it favours box-shaped regions and under-credits
irregular clusters -- state this when comparing with U-Net / Mask R-CNN / YOLOv8-seg.

By default the model is a single-class "region" detector (as in the paper's
Table 4 setup), so the diseased/non-diseased numbers are only a heuristic
(a patch counts as 'diseased' if anything is detected). Use --two-class for a
real classification result. Results -> outputs/fasterrcnn/
"""
import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from ganglion import config as C
from ganglion import data as D
from ganglion import metrics as M
from ganglion.config import tqdm


class FRCNNPatchDataset(Dataset):
    def __init__(self, df, root, patch_size, use_clahe=False, use_augment=False, two_class=False):
        self.rows = df[["img_path", "mask_path", "inst_path", "category", "label"]].to_dict("records")
        self.root, self.size = Path(root), patch_size
        self.use_clahe, self.use_augment, self.two_class = use_clahe, use_augment, two_class

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = D.read_rgb(self.root / r["img_path"])
        if self.use_clahe:
            img = D.apply_clahe(img)
        with open(self.root / r["inst_path"]) as f:
            instances = json.load(f)
        boxes = np.array([i["bbox"] for i in instances
                          if i["bbox"][2] - i["bbox"][0] >= 1 and i["bbox"][3] - i["bbox"][1] >= 1],
                         dtype=np.float32).reshape(-1, 4)
        s = self.size
        if self.use_augment:   # flips only: rotations / crops would need the boxes re-derived
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                if len(boxes):
                    boxes[:, [0, 2]] = s - boxes[:, [2, 0]]
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
                if len(boxes):
                    boxes[:, [1, 3]] = s - boxes[:, [3, 1]]
        cls_id = (1 if r["category"] == "diseased" else 2) if self.two_class else 1
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.full((len(boxes),), cls_id, dtype=torch.int64),
                  "image_id": torch.tensor([idx])}
        gt_mask = (D.read_mask(self.root / r["mask_path"]) > 127).astype(np.uint8)
        img_t = torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255.0
        return img_t, target, gt_mask, int(r["label"])


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(two_class=False, pretrained=True, min_size=None, max_size=None):
    kw = {}
    if min_size:
        kw["min_size"] = min_size
    if max_size:
        kw["max_size"] = max_size
    m = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
                                weights_backbone=None, **kw)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features,
                                                  3 if two_class else 2)
    return m


def masks_from_boxes(boxes, scores, thresh, size):
    mask = np.zeros((size, size), dtype=np.uint8)
    for box, score in zip(boxes, scores):
        if score < thresh:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(size, x2), min(size, y2)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    return mask


@torch.no_grad()
def evaluate(model, loader, device, size, thresh=0.5, two_class=False, keep_masks=False, detect=False):
    model.eval()
    res = M.new_result()
    pred_masks, gt_masks = [], []
    for imgs, _t, gts, plabels in loader:
        outputs = model([im.to(device) for im in imgs])
        for out, gt, plabel in zip(outputs, gts, plabels):
            boxes, scores = out["boxes"].cpu().numpy(), out["scores"].cpu().numpy()
            pm = masks_from_boxes(boxes, scores, thresh, size)
            d, i = M.dice_iou_from_masks(pm, gt)
            res["per_sample_dice"].append(d)
            res["per_sample_iou"].append(i)
            keep = scores >= thresh
            if detect:
                M.add_detection(res, boxes[keep], scores[keep], D.boxes_from_mask(gt))
            if two_class:
                lab, p_non = M.vote_label(out["labels"].cpu().numpy()[keep] - 1, scores[keep])
                if lab is None:
                    lab = 1 - plabel                         # nothing detected -> counted as a miss
            else:                                            # heuristic: "something detected" == diseased
                max_score = float(scores.max()) if len(scores) else 0.0
                lab, p_non = (0 if max_score >= thresh else 1), 1.0 - max_score
            res["y_true"].append(int(plabel))
            res["y_pred"].append(int(lab))
            res["y_prob"].append(float(p_non))
            if keep_masks:
                pred_masks.append(pm); gt_masks.append(gt)
    return (res, pred_masks, gt_masks) if keep_masks else res


# ---- spatial-context analysis ------------------------------------------------
def _centroid(mask):
    ys, xs = np.nonzero(mask)
    return None if len(xs) == 0 else np.array([xs.mean(), ys.mean()])


def _boundary(mask):
    cnts = D._find_contours((mask > 0).astype(np.uint8))
    return np.vstack([c.reshape(-1, 2) for c in cnts]) if cnts else np.empty((0, 2))


def centroid_displacement_error(pred_masks, gt_masks):
    errs = []
    for pm, gm in zip(pred_masks, gt_masks):
        cp, cg = _centroid(pm), _centroid(gm)
        if cp is not None and cg is not None:
            errs.append(float(np.linalg.norm(cp - cg)))
    return np.array(errs)


def boundary_hausdorff_distance(pred_masks, gt_masks):
    out = []
    for pm, gm in zip(pred_masks, gt_masks):
        bp, bg = _boundary(pm), _boundary(gm)
        if len(bp) and len(bg):
            out.append(max(directed_hausdorff(bp, bg)[0], directed_hausdorff(bg, bp)[0]))
    return np.array(out)


def size_stratified_dice(dice_scores, gt_masks, n_bins=3):
    areas = np.array([m.sum() for m in gt_masks])
    if len(areas) == 0:
        return pd.DataFrame()
    tier = pd.qcut(areas, q=n_bins, labels=False, duplicates="drop")
    df = pd.DataFrame({"dice": dice_scores, "tier": tier + 1, "area": areas})
    return df.groupby("tier").agg(mean_dice=("dice", "mean"), std=("dice", "std"),
                                  n=("dice", "count"), mean_gt_area=("area", "mean"))


def spatial_report(model, val_loader, device, size, thresh, two_class, out_dir, tag):
    """Centroid / Hausdorff / size-stratified analysis on the loader's split (call it with the TEST loader)."""
    res, pms, gms = evaluate(model, val_loader, device, size, thresh, two_class, keep_masks=True)
    ce, hd = centroid_displacement_error(pms, gms), boundary_hausdorff_distance(pms, gms)
    ce_m, ce_lo, ce_hi = M.bootstrap_mean_ci(ce)
    hd_m, hd_lo, hd_hi = M.bootstrap_mean_ci(hd)
    strat = size_stratified_dice(res["per_sample_dice"], gms)
    print(f"\nSpatial-error profile ({size}x{size} patches, pixels):")
    print(f"  Centroid displacement error : {ce_m:.2f}  [95% CI {ce_lo:.2f}-{ce_hi:.2f}]  (n={len(ce)})")
    print(f"  Boundary Hausdorff distance : {hd_m:.2f}  [95% CI {hd_lo:.2f}-{hd_hi:.2f}]  (n={len(hd)})")
    print("  Dice by ground-truth region size (tier 1 = smallest):\n" + strat.round(4).to_string())
    M.save_json({"centroid_error": [ce_m, ce_lo, ce_hi], "hausdorff": [hd_m, hd_lo, hd_hi],
                 "size_stratified_dice": strat.reset_index().to_dict("records")},
                Path(out_dir) / f"spatial_{tag}.json")


# ---- training -------------------------------------------------------------------
def train_one(args, root, train_df, val_df, device, out_dir, tag, use_clahe, use_aug, epochs, resume=False):
    C.seed_everything(args.seed)
    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out_dir / f"best_{tag}.pth", ckpt_dir / f"last_{tag}.pth"

    mk = lambda df, clahe, aug: FRCNNPatchDataset(df, root, args.patch, clahe, aug, args.two_class)
    train_ds, val_ds = mk(train_df, use_clahe, use_aug), mk(val_df, use_clahe, False)
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_fn, pin_memory=(device == "cuda"))
    train_loader, val_loader = DataLoader(train_ds, shuffle=True, **kw), DataLoader(val_ds, shuffle=False, **kw)
    print(f"[{tag}] train patches={len(train_ds)} val patches={len(val_ds)}")

    model = build_model(args.two_class, not args.no_pretrained, args.min_size, args.max_size).to(device)
    optimizer = optim.SGD([p for p in model.parameters() if p.requires_grad], lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    history = {k: [] for k in ("train_loss", "val_dice", "val_iou", "val_acc")}
    best_score, start_epoch = -1.0, 1
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"]); optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        history, best_score, start_epoch = ck["history"], ck["best_score"], ck["epoch"] + 1
        print(f"[{tag}] resumed from epoch {ck['epoch']}")
    elif resume:
        print(f"[{tag}] no checkpoint at {last_path}; starting fresh")

    print("=" * 70 + f"\nTRAINING [{tag}] Faster R-CNN {args.patch}x{args.patch} | CLAHE={use_clahe} aug={use_aug} "
          f"two_class={args.two_class} | epochs {start_epoch}..{epochs} | device={device}\n" + "=" * 70)
    epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running = 0.0
        for imgs, targets, _g, _p in tqdm(train_loader, desc=f"[{tag}] epoch {epoch}/{epochs}", leave=False):
            imgs = [im.to(device) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(imgs, targets).values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
        scheduler.step()
        train_loss = running / max(len(train_loader), 1)

        res = evaluate(model, val_loader, device, args.patch, args.score_thresh, args.two_class)
        dice, iou = float(np.mean(res["per_sample_dice"])), float(np.mean(res["per_sample_iou"]))
        acc = accuracy_score(res["y_true"], res["y_pred"])
        for k, v in zip(history, (train_loss, dice, iou, acc)):
            history[k].append(float(v))
        print(f"[{tag}] epoch {epoch:3d}/{epochs} | loss {train_loss:.4f} | dice {dice:.4f} iou {iou:.4f} acc {acc * 100:.1f}%")

        score = (0.6 * dice + 0.4 * acc) if args.two_class else dice
        if score > best_score:
            best_score = score
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "score": score}, best_path)
            print(f"   * new best (score {score:.4f})")
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "history": history, "best_score": best_score}, last_path)
        if epoch % 10 == 0:
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(), "history": history}, ckpt_dir / f"{tag}_epoch_{epoch:03d}.pth")

    if not best_path.exists():
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "score": best_score}, best_path)
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    print(f"[{tag}] best checkpoint: epoch {ck['epoch']} (score {ck['score']:.4f})")
    M.save_json(history, out_dir / f"history_{tag}.json")
    M.plot_history(history, out_dir / f"curves_{tag}.png", f"Faster R-CNN [{tag}]")
    return model


def eval_loader(args, root, df, use_clahe, device):
    ds = FRCNNPatchDataset(df, root, args.patch, use_clahe, False, args.two_class)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                      collate_fn=collate_fn, pin_memory=(device == "cuda"))


def evaluate_split(args, model, loader, df, device):
    res = evaluate(model, loader, device, args.patch, args.score_thresh, args.two_class, detect=True)
    res["groups"] = df["group_id"].tolist()
    return res


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p)
    g = p.add_argument_group("Faster R-CNN")
    g.add_argument("--patch", type=int, default=320)
    g.add_argument("--epochs", type=int, default=50)
    g.add_argument("--batch-size", type=int, default=4)
    g.add_argument("--lr", type=float, default=5e-4)
    g.add_argument("--score-thresh", type=float, default=0.5)
    g.add_argument("--two-class", action="store_true", help="detector classes = diseased / non-diseased (real classification)")
    g.add_argument("--clahe", action="store_true", help="main run: apply CLAHE")
    g.add_argument("--aug", action="store_true", help="main run: flip augmentation")
    g.add_argument("--min-size", type=int, default=None, help="torchvision default is 800; e.g. 640 trains faster")
    g.add_argument("--max-size", type=int, default=None)
    g.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    ws = C.make_workspace(args.data_root, args.work_dir, args.output_dir)
    device = C.resolve_device(args.device)
    C.seed_everything(args.seed)
    out_dir = ws.output_dir / ("fasterrcnn_2class" if args.two_class else "fasterrcnn")
    M.save_run_config(out_dir, args, "ablation" if args.ablation else "main")
    epochs = 1 if args.smoke else args.epochs
    if args.smoke:
        args.workers, args.batch_size = 0, 2
        if args.min_size is None:
            args.min_size = args.max_size = 320

    split = D.build_split_index(ws, **C.split_kwargs(args))
    patches = D.generate_patches(ws, split, args.patch, force=args.force_prepare)
    root = D.patches_root(ws, args.patch)
    patches = patches.merge(split[["image_name", "group_id"]].drop_duplicates(), on="image_name", how="left")
    train_df, val_df, test_df = (patches[patches.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if args.smoke:
        train_df, val_df, test_df = (D.subsample(d, n, args.seed) for d, n in ((train_df, 16), (val_df, 8), (test_df, 8)))
        out_dir = out_dir / "_smoke"
    if len(test_df) == 0:
        print("WARNING: no test split (--test-fraction 0) -> reporting on the VALIDATION split (optimistic).")
        test_df = val_df
    print(f"device={device} | patches: train={len(train_df)} val={len(val_df)} test={len(test_df)} "
          f"(slides: {train_df.group_id.nunique()}/{val_df.group_id.nunique()}/{test_df.group_id.nunique()})")
    if not args.two_class:
        print("NOTE: single-class detector -> tile-level diseased/non-diseased metrics are a heuristic proxy (see --help).")

    def run(tag, clahe, aug, resume=False):
        model = train_one(args, root, train_df, val_df, device, out_dir, tag, clahe, aug, epochs, resume)
        val_loader, test_loader = eval_loader(args, root, val_df, clahe, device), eval_loader(args, root, test_df, clahe, device)
        res_val = evaluate_split(args, model, val_loader, val_df, device)
        res_test = evaluate_split(args, model, test_loader, test_df, device)
        M.save_report(f"Faster R-CNN [{tag}] -- VALIDATION split", res_val, out_dir, tag + "_val")
        M.save_report(f"Faster R-CNN [{tag}] -- TEST split (reported)", res_test, out_dir, tag + "_test")
        return model, test_loader, res_test

    if not args.ablation:
        model, test_loader, _res = run("main", args.clahe, args.aug, args.resume)
        spatial_report(model, test_loader, device, args.patch, args.score_thresh, args.two_class, out_dir, "main_test")
    else:
        runs = []
        for arm in args.arms:
            clahe, aug = C.ARM_FLAGS[arm]
            _m, _l, res = run(f"arm_{arm}", clahe, aug)
            runs.append({"config": arm, "res": res})
        M.ablation_summary(runs, out_dir, name="ablation_test")
        if len(runs) > 2:
            print("\nAll-pairs significance on per-slide mean Dice (Wilcoxon + Cohen's d, Bonferroni):")
            print(M.pairwise_significance_matrix({r["config"]: M.per_group_mean(r["res"]["per_sample_dice"], r["res"].get("groups"))
                                                  for r in runs}).to_string(index=False))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x, w = np.arange(len(runs)), 0.35
        ax.bar(x - w / 2, [np.mean(r["res"]["per_sample_dice"]) for r in runs], w, label="Dice (box-fill proxy)")
        ax.bar(x + w / 2, [np.mean(r["res"]["per_sample_iou"]) for r in runs], w, label="IoU (box-fill proxy)")
        ax.set_xticks(x); ax.set_xticklabels([r["config"] for r in runs]); ax.legend()
        ax.set_title("Faster R-CNN ablation (test split)")
        fig.tight_layout(); fig.savefig(out_dir / "ablation_bar_chart.png", dpi=130); plt.close(fig)
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()

