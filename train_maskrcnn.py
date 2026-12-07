#!/usr/bin/env python
"""Mask R-CNN (ResNet-50 FPN, COCO-pretrained) for ganglion-cell instance segmentation.

    python train_maskrcnn.py --smoke             # 1-epoch sanity check
    python train_maskrcnn.py                     # main run: 320x320 tiles, 50 epochs, horizontal-flip augmentation
    python train_maskrcnn.py --ablation          # baseline / +CLAHE / +augmentation / +both (reported on the TEST split)
    python train_maskrcnn.py --resume

Every connected foreground blob of a tile becomes one instance, labelled by the
tile's category (1 = diseased, 2 = non-diseased). Results -> outputs/maskrcnn/
"""
import argparse
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from ganglion import config as C
from ganglion import data as D
from ganglion import metrics as M
from ganglion.config import tqdm

NUM_CLASSES = 3  # background + diseased + non_diseased


class InstanceDataset(Dataset):
    def __init__(self, df, root, instances, use_clahe=False, use_augment=False):
        self.rows = df[["tile_id", "img_path", "category"]].to_dict("records")
        self.root, self.instances = Path(root), instances
        self.use_clahe, self.use_augment = use_clahe, use_augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = D.read_rgb(self.root / r["img_path"])
        if self.use_clahe:
            img = D.apply_clahe(img)
        h, w = img.shape[:2]
        cat_id = 1 if r["category"] == "diseased" else 2

        boxes, masks, areas = [], [], []
        for inst in self.instances[r["tile_id"]]:
            boxes.append(inst["bbox"])
            areas.append(inst["area"])
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [np.asarray(inst["seg"], dtype=np.int32).reshape(-1, 2)], 1)
            masks.append(m)

        if self.use_augment and random.random() < 0.5:           # horizontal flip
            img = np.ascontiguousarray(img[:, ::-1])
            masks = [np.ascontiguousarray(m[:, ::-1]) for m in masks]
            boxes = [[w - x1, y0, w - x0, y1] for (x0, y0, x1, y1) in boxes]

        n = len(boxes)
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.full((n,), cat_id, dtype=torch.int64),
            "masks": torch.as_tensor(np.stack(masks), dtype=torch.uint8),
            "image_id": torch.tensor([idx]),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.zeros((n,), dtype=torch.int64),
        }
        img_t = torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255.0   # the model normalises internally
        return img_t, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(pretrained=True, min_size=None, max_size=None):
    kw = {}
    if min_size:
        kw["min_size"] = min_size
    if max_size:
        kw["max_size"] = max_size
    model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
                                  weights_backbone=None, **kw)
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, NUM_CLASSES)
    in_m = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_m, 256, NUM_CLASSES)
    return model


@torch.no_grad()
def evaluate(model, loader, device, score_thresh=0.5, detect=False):
    """Pixel level: merged-instance Dice/IoU per tile. Tile level: score-weighted vote for the class.
    Region level (detect=True): predicted boxes vs boxes of the ground-truth connected regions."""
    model.eval()
    res = M.new_result()
    for images, targets in loader:
        outputs = model([im.to(device) for im in images])
        for tgt, out in zip(targets, outputs):
            gt = tgt["masks"].numpy().max(axis=0)
            keep = out["scores"] >= score_thresh
            if keep.any():
                pred = (out["masks"][keep, 0] > 0.5).any(dim=0).cpu().numpy()
            else:
                pred = np.zeros_like(gt)
            d, i = M.dice_iou_from_masks(pred, gt)
            res["per_sample_dice"].append(d)
            res["per_sample_iou"].append(i)
            if detect:
                M.add_detection(res, out["boxes"][keep].cpu().numpy(), out["scores"][keep].cpu().numpy(),
                                D.boxes_from_mask(gt))

            true_label = int(tgt["labels"][0].item()) - 1                 # 0 = diseased, 1 = non-diseased
            labels = (out["labels"][keep] - 1).cpu().numpy()
            scores = out["scores"][keep].cpu().numpy()
            pred_label, p_non = M.vote_label(labels, scores)
            if pred_label is None:                                        # nothing detected -> counted as a miss
                pred_label = 1 - true_label
            res["y_true"].append(true_label)
            res["y_pred"].append(pred_label)
            res["y_prob"].append(p_non)
    return res


@torch.no_grad()
def save_prediction_grid(model, dataset, path, device, n=4, score_thresh=0.5):
    model.eval()
    idxs = random.Random(0).sample(range(len(dataset)), min(n, len(dataset)))
    fig, axes = plt.subplots(len(idxs), 3, figsize=(12, 4 * len(idxs)), squeeze=False)
    for r, idx in enumerate(idxs):
        img_t, tgt = dataset[idx]
        out = model([img_t.to(device)])[0]
        img = img_t.permute(1, 2, 0).numpy()
        gt = tgt["masks"].numpy().max(axis=0)
        keep = out["scores"] >= score_thresh
        pred = (out["masks"][keep, 0] > 0.5).any(dim=0).cpu().numpy() if keep.any() else np.zeros_like(gt)
        axes[r, 0].imshow(img); axes[r, 0].set_title("Tile")
        axes[r, 1].imshow(gt, cmap="gray"); axes[r, 1].set_title("Ground truth")
        axes[r, 2].imshow(img); axes[r, 2].imshow(pred, cmap="Reds", alpha=0.5)
        axes[r, 2].set_title(f"Prediction ({int(keep.sum())} instances)")
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def train_one(args, root, instances, train_df, val_df, device, out_dir, tag, use_clahe, use_aug, epochs, resume=False):
    C.seed_everything(args.seed)
    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out_dir / f"best_{tag}.pth", ckpt_dir / f"last_{tag}.pth"

    train_ds = InstanceDataset(train_df, root, instances, use_clahe, use_aug)
    val_ds = InstanceDataset(val_df, root, instances, use_clahe, False)
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_fn, pin_memory=(device == "cuda"))
    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    print(f"[{tag}] train tiles={len(train_ds)} val tiles={len(val_ds)}")

    model = build_model(not args.no_pretrained, args.min_size, args.max_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    history = {k: [] for k in ("train_loss", "val_dice", "val_iou", "val_acc", "val_f1", "lr")}
    best = {"dice": 0.0, "acc": 0.0, "f1": 0.0}
    start_epoch, patience_counter = 1, 0
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"]); optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        history, best, patience_counter = ck["history"], ck["best_metrics"], ck.get("patience_counter", 0)
        start_epoch = ck["epoch"] + 1
        print(f"[{tag}] resumed from epoch {ck['epoch']}")
    elif resume:
        print(f"[{tag}] no checkpoint at {last_path}; starting fresh")

    print("=" * 70 + f"\nTRAINING [{tag}] Mask R-CNN {args.tile}x{args.tile} | CLAHE={use_clahe} aug={use_aug} | "
          f"epochs {start_epoch}..{epochs} | device={device}\n" + "=" * 70)
    epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running = 0.0
        for images, targets in tqdm(train_loader, desc=f"[{tag}] epoch {epoch}/{epochs}", leave=False):
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running += loss.item()
        train_loss = running / max(len(train_loader), 1)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        res = evaluate(model, val_loader, device)
        dice, iou = float(np.mean(res["per_sample_dice"])), float(np.mean(res["per_sample_iou"]))
        acc = accuracy_score(res["y_true"], res["y_pred"])
        f1 = f1_score(res["y_true"], res["y_pred"], average="weighted", zero_division=0)
        cm = confusion_matrix(res["y_true"], res["y_pred"], labels=[0, 1])
        for k, v in zip(history, (train_loss, dice, iou, acc, f1, lr_now)):
            history[k].append(float(v))
        print(f"[{tag}] epoch {epoch:3d}/{epochs} | loss {train_loss:.4f} | dice {dice:.4f} iou {iou:.4f} "
              f"acc {acc * 100:.1f}% f1 {f1:.4f} | lr {lr_now:.1e} | cm {cm.tolist()}")

        if 0.6 * dice + 0.4 * acc > 0.6 * best["dice"] + 0.4 * best["acc"]:
            best = {"dice": dice, "acc": acc, "f1": f1}
            patience_counter = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "metrics": best}, best_path)
            print(f"   * new best (dice {dice:.4f}, acc {acc * 100:.1f}%)")
        else:
            patience_counter += 1
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "history": history, "best_metrics": best,
                    "patience_counter": patience_counter}, last_path)
        if epoch % 10 == 0:
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(), "history": history}, ckpt_dir / f"{tag}_epoch_{epoch:03d}.pth")
        if patience_counter >= args.patience:
            print(f"   early stopping at epoch {epoch}")
            break

    if not best_path.exists():
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "metrics": best}, best_path)
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    print(f"[{tag}] best checkpoint: epoch {ck['epoch']} | dice {ck['metrics']['dice']:.4f} acc {ck['metrics']['acc']:.4f}")
    M.save_json(history, out_dir / f"history_{tag}.json")
    M.plot_history(history, out_dir / f"curves_{tag}.png", f"Mask R-CNN [{tag}]")
    save_prediction_grid(model, val_ds, out_dir / "vis" / f"{tag}_final.png", device)
    return model, history


def evaluate_split(args, model, root, instances, df, device, use_clahe):
    ds = InstanceDataset(df, root, instances, use_clahe, False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        collate_fn=collate_fn, pin_memory=(device == "cuda"))
    res = evaluate(model, loader, device, detect=True)
    res["groups"] = df["group_id"].tolist()
    return res


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p)
    g = p.add_argument_group("Mask R-CNN")
    g.add_argument("--tile", type=int, default=320)
    g.add_argument("--stride", type=int, default=240)
    g.add_argument("--epochs", type=int, default=50)
    g.add_argument("--batch-size", type=int, default=2)
    g.add_argument("--lr", type=float, default=0.005)
    g.add_argument("--patience", type=int, default=15)
    g.add_argument("--min-size", type=int, default=None,
                   help="torchvision rescales images so the short side = 800 by default. "
                        "Use e.g. --min-size 640 --max-size 640 to train faster / with less GPU memory.")
    g.add_argument("--max-size", type=int, default=None)
    g.add_argument("--clahe", action="store_true", help="main run: apply CLAHE")
    g.add_argument("--no-aug", action="store_true", help="main run: disable the horizontal-flip augmentation")
    g.add_argument("--no-pretrained", action="store_true", help="do not download COCO weights (random init)")
    return p.parse_args()


def main():
    args = parse_args()
    ws = C.make_workspace(args.data_root, args.work_dir, args.output_dir)
    device = C.resolve_device(args.device)
    C.seed_everything(args.seed)
    out_dir = ws.output_dir / "maskrcnn"
    M.save_run_config(out_dir, args, "ablation" if args.ablation else "main")
    epochs = 1 if args.smoke else args.epochs
    if args.smoke:
        args.workers, args.batch_size = 0, 2
        if args.min_size is None:
            args.min_size = args.max_size = 320       # keep the smoke test quick on CPU

    split = D.build_split_index(ws, **C.split_kwargs(args))
    tiles = D.generate_tiles(ws, split, args.tile, args.stride, force=args.force_prepare)
    root = D.tiles_root(ws, args.tile, args.stride)
    tiles, instances = D.attach_instances(root, tiles, force=args.force_prepare)
    tiles = tiles.merge(split[["image_name", "group_id"]].drop_duplicates(), on="image_name", how="left")
    train_df, val_df, test_df = (tiles[tiles.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if args.smoke:
        train_df, val_df, test_df = (D.subsample(d, n, args.seed) for d, n in ((train_df, 16), (val_df, 8), (test_df, 8)))
        out_dir = out_dir / "_smoke"
    if len(test_df) == 0:
        print("WARNING: no test split (--test-fraction 0) -> reporting on the VALIDATION split (optimistic).")
        test_df = val_df
    print(f"device={device} | tiles: train={len(train_df)} val={len(val_df)} test={len(test_df)} "
          f"(slides: {train_df.group_id.nunique()}/{val_df.group_id.nunique()}/{test_df.group_id.nunique()})")

    def run(tag, clahe, aug, resume=False):
        model, _h = train_one(args, root, instances, train_df, val_df, device, out_dir, tag, clahe, aug, epochs, resume)
        res_val = evaluate_split(args, model, root, instances, val_df, device, clahe)
        res_test = evaluate_split(args, model, root, instances, test_df, device, clahe)
        M.save_report(f"Mask R-CNN [{tag}] -- VALIDATION split", res_val, out_dir, tag + "_val")
        M.save_report(f"Mask R-CNN [{tag}] -- TEST split (reported)", res_test, out_dir, tag + "_test")
        return res_test

    if not args.ablation:
        run("main", args.clahe, not args.no_aug, args.resume)
    else:
        runs = []
        for arm in args.arms:
            clahe, aug = C.ARM_FLAGS[arm]
            runs.append({"config": arm, "res": run(f"arm_{arm}", clahe, aug)})
        M.ablation_summary(runs, out_dir, name="ablation_test")
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()

