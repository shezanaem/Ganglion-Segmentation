#!/usr/bin/env python
"""U-Net decoder on a pretrained ResNet-50 encoder (segmentation + diseased/non-diseased head).

    python train_unet.py --smoke                 # 1-epoch sanity check (a minute or two)
    python train_unet.py                         # U-Net + ResNet-50: 128x128 tiles, 50 epochs, flip/rot/crop augmentation
    python train_unet.py --arch unet             # classic U-Net (random init), 250 epochs by default (as in Table 7)
    python train_unet.py --ablation              # baseline / +CLAHE / +augmentation / +both  (reported on the TEST split)
    python train_unet.py --resume                # continue an interrupted main run

Model selection uses the VALIDATION split; the reported numbers come from the held-out TEST split.
Results -> outputs/unet_resnet50/ (or outputs/unet_plain/)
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
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as tv_models
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from ganglion import config as C
from ganglion import data as D
from ganglion import metrics as M
from ganglion.config import tqdm

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SEG_LOSS_WEIGHT, CLS_LOSS_WEIGHT = 0.7, 0.3


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def augment_image_and_mask(img, mask, img_size):
    if random.random() < 0.5:
        img, mask = np.fliplr(img).copy(), np.fliplr(mask).copy()
    if random.random() < 0.5:
        img, mask = np.flipud(img).copy(), np.flipud(mask).copy()
    if random.random() < 0.75:
        k = random.choice([1, 2, 3])
        img, mask = np.rot90(img, k).copy(), np.rot90(mask, k).copy()
    if random.random() < 0.3:
        h, w = img.shape[:2]
        crop = random.randint(int(0.85 * h), h)
        sh, sw = random.randint(0, h - crop), random.randint(0, w - crop)
        img, mask = img[sh:sh + crop, sw:sw + crop], mask[sh:sh + crop, sw:sw + crop]
        img = cv2.resize(img, (img_size, img_size))
        mask = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
    return img, mask


class GanglionDataset(Dataset):
    def __init__(self, df, root, img_size, use_clahe=False, augment=False):
        self.items = list(zip(df["img_path"], df["mask_path"], df["label"]))
        self.root, self.img_size = Path(root), img_size
        self.use_clahe, self.augment = use_clahe, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ip, mp, label = self.items[idx]
        img = D.read_rgb(self.root / ip)
        mask = D.read_mask(self.root / mp)
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size))
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        if self.use_clahe:
            img = D.apply_clahe(img)
        mask = (mask > 127).astype(np.float32)
        if self.augment:
            img, mask = augment_image_and_mask(img, mask, self.img_size)
        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return (torch.from_numpy(x.transpose(2, 0, 1).copy()),
                torch.from_numpy(mask).unsqueeze(0),
                torch.tensor(int(label), dtype=torch.long))


def foreground_ratio(root, mask_paths, n=200, seed=0):
    rng = random.Random(seed)
    paths = rng.sample(list(mask_paths), min(n, len(mask_paths)))
    total = fg = 0
    for p in paths:
        m = D.read_mask(Path(root) / p)
        total += m.size
        fg += int((m > 127).sum())
    return fg / total if total else 0.1


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)))


class UNetResNet50(nn.Module):
    """U-Net decoder over ResNet-50 stages + classification head on the bottleneck."""

    def __init__(self, num_classes_cls=2, pretrained=True):
        super().__init__()
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = tv_models.resnet50(weights=weights)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)   # H/2,  64ch
        self.maxpool = resnet.maxpool                                      # H/4
        self.layer1, self.layer2 = resnet.layer1, resnet.layer2            # H/4 256ch, H/8 512ch
        self.layer3, self.layer4 = resnet.layer3, resnet.layer4            # H/16 1024ch, H/32 2048ch

        def up_block(in_ch, skip_ch, out_ch):
            return nn.ModuleDict({"up": nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
                                  "conv": ConvBlock(out_ch + skip_ch, out_ch)})

        self.up4 = up_block(2048, 1024, 512)
        self.up3 = up_block(512, 512, 256)
        self.up2 = up_block(256, 256, 128)
        self.up1 = up_block(128, 64, 64)
        self.up0 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.final_conv = ConvBlock(32, 32)
        self.seg_out = nn.Conv2d(32, 1, 1)
        nn.init.constant_(self.seg_out.bias, 0.5)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(inplace=True),
                                        nn.Dropout(0.5), nn.Linear(256, num_classes_cls))

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.maxpool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        cls_logits = self.classifier(self.global_pool(s4).flatten(1))
        d = self.up4["conv"](torch.cat([self.up4["up"](s4), s3], 1))
        d = self.up3["conv"](torch.cat([self.up3["up"](d), s2], 1))
        d = self.up2["conv"](torch.cat([self.up2["up"](d), s1], 1))
        d = self.up1["conv"](torch.cat([self.up1["up"](d), s0], 1))
        d = self.final_conv(self.up0(d))
        return self.seg_out(d), cls_logits


class StandardUNet(nn.Module):
    """Classic 4-level U-Net (64-128-256-512-1024, random init) + the same classification head on the bottleneck.

    NOTE: the original StandardUNet notebook was not part of the files supplied for this refactor;
    this is a faithful re-implementation of the standard architecture. Please compare it with your
    original definition before reporting "U-Net" numbers.
    """

    def __init__(self, num_classes_cls=2, base=64):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([ConvBlock(3, c[0]), ConvBlock(c[0], c[1]), ConvBlock(c[1], c[2]), ConvBlock(c[2], c[3])])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c[3], c[4])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(c[4], c[3], 2, stride=2), nn.ConvTranspose2d(c[3], c[2], 2, stride=2),
                                  nn.ConvTranspose2d(c[2], c[1], 2, stride=2), nn.ConvTranspose2d(c[1], c[0], 2, stride=2)])
        self.dec = nn.ModuleList([ConvBlock(c[3] * 2, c[3]), ConvBlock(c[2] * 2, c[2]),
                                  ConvBlock(c[1] * 2, c[1]), ConvBlock(c[0] * 2, c[0])])
        self.seg_out = nn.Conv2d(c[0], 1, 1)
        nn.init.constant_(self.seg_out.bias, 0.5)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Linear(c[4], 256), nn.ReLU(inplace=True), nn.Dropout(0.5),
                                        nn.Linear(256, num_classes_cls))

    def forward(self, x):
        skips = []
        for blk in self.enc:
            x = blk(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        cls_logits = self.classifier(self.global_pool(x).flatten(1))
        for up, dec, skip in zip(self.ups, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.seg_out(x), cls_logits


def build_model(args):
    if args.arch == "unet":
        return StandardUNet()
    return UNetResNet50(pretrained=not args.no_pretrained)


# --------------------------------------------------------------------------- #
# loss / metrics
# --------------------------------------------------------------------------- #
def dice_loss(logits, target, smooth=1.0):
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(1)
    return 1 - ((2.0 * inter + smooth) / (p.sum(1) + t.sum(1) + smooth)).mean()


class CombinedLoss:
    def __init__(self, seg_pos_weight, cls_weights, device):
        self.pos_weight = torch.tensor([seg_pos_weight], device=device)
        self.cls_weights = torch.tensor(cls_weights, dtype=torch.float32, device=device)

    def __call__(self, seg_out, mask, cls_logits, label):
        bce = F.binary_cross_entropy_with_logits(seg_out, mask, pos_weight=self.pos_weight)
        seg_loss = 0.5 * bce + 0.5 * dice_loss(seg_out, mask)
        cls_loss = F.cross_entropy(cls_logits, label, weight=self.cls_weights)
        return SEG_LOSS_WEIGHT * seg_loss + CLS_LOSS_WEIGHT * cls_loss, seg_loss, cls_loss


def dice_iou_per_sample(logits, target, thr=0.5, eps=1e-6):
    pred = (torch.sigmoid(logits) >= thr).float().flatten(1)
    t = target.flatten(1)
    inter = (pred * t).sum(1)
    dice = (2 * inter + eps) / (pred.sum(1) + t.sum(1) + eps)
    iou = (inter + eps) / (pred.sum(1) + t.sum(1) - inter + eps)
    return dice, iou


@torch.no_grad()
def evaluate(model, loader, device, criterion=None, detect=False):
    model.eval()
    res = M.new_result()
    loss_sum, n_batches = 0.0, 0
    for imgs, masks, labels in loader:
        imgs, masks, labels = imgs.to(device), masks.to(device), labels.to(device)
        seg, cls = model(imgs)
        if criterion is not None:
            loss_sum += criterion(seg, masks, cls, labels)[0].item()
            n_batches += 1
        d, i = dice_iou_per_sample(seg, masks)
        res["per_sample_dice"] += d.cpu().tolist()
        res["per_sample_iou"] += i.cpu().tolist()
        res["y_true"] += labels.cpu().tolist()
        res["y_pred"] += cls.argmax(1).cpu().tolist()
        res["y_prob"] += torch.softmax(cls, 1)[:, 1].cpu().tolist()     # P(non-diseased)
        if detect:   # region level: boxes of connected regions, prediction vs ground truth
            pm = (torch.sigmoid(seg) >= 0.5).cpu().numpy()[:, 0]
            gm = masks.cpu().numpy()[:, 0]
            for a, b in zip(pm, gm):
                pb = D.boxes_from_mask(a)
                M.add_detection(res, pb, np.ones(len(pb)), D.boxes_from_mask(b))
    res["loss"] = loss_sum / max(n_batches, 1)
    return res


@torch.no_grad()
def save_prediction_grid(model, dataset, path, device, n=4):
    model.eval()
    n = min(n, len(dataset))
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n), squeeze=False)
    for r in range(n):
        img_t, mask_t, label_t = dataset[r]
        seg, cls = model(img_t.unsqueeze(0).to(device))
        pred = (torch.sigmoid(seg)[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
        pred_label = int(cls.argmax(1).item())
        img = np.clip(img_t.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN, 0, 1)
        gt = mask_t[0].numpy()
        names = ["Diseased", "Non-Dis"]
        ok = "OK" if pred_label == int(label_t) else "X"
        axes[r, 0].imshow(img); axes[r, 0].set_title(f"[{ok}] true: {names[int(label_t)]} | pred: {names[pred_label]}")
        axes[r, 1].imshow(gt, cmap="gray"); axes[r, 1].set_title("Ground truth")
        axes[r, 2].imshow(img); axes[r, 2].imshow(pred, cmap="Reds", alpha=0.5)
        axes[r, 2].set_title(f"Prediction (Dice {2 * (pred * gt).sum() / (pred.sum() + gt.sum() + 1e-6):.3f})")
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def make_loader(ds, args, shuffle, device):
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
                      pin_memory=(device == "cuda"))


def train_one(args, tiles_root, train_df, val_df, device, out_dir, tag, use_clahe, use_aug, epochs, resume=False):
    """Trains on `train`, selects the checkpoint on `val`; returns (model, history, val result, TEST result)."""
    C.seed_everything(args.seed)
    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out_dir / f"best_{tag}.pth", ckpt_dir / f"last_{tag}.pth"

    train_ds = GanglionDataset(train_df, tiles_root, args.tile, use_clahe, use_aug)
    val_ds = GanglionDataset(val_df, tiles_root, args.tile, use_clahe, False)
    train_loader, val_loader = make_loader(train_ds, args, True, device), make_loader(val_ds, args, False, device)

    # class-balance statistics from the TRAIN split only
    ratios, counts = {}, {}
    for lab, name in ((0, "diseased"), (1, "non_diseased")):
        sub = train_df[train_df.label == lab]
        counts[lab] = max(len(sub), 1)
        ratios[lab] = foreground_ratio(tiles_root, sub["mask_path"].tolist()) if len(sub) else 0.1
    total = sum(counts.values())
    fg = max(sum(counts[l] * ratios[l] for l in counts) / total, 1e-6)
    seg_pos_weight = max(1.0, min(5.0, (1.0 - fg) / fg))
    cls_weights = [total / (2 * counts[0]), total / (2 * counts[1])]
    criterion = CombinedLoss(seg_pos_weight, cls_weights, device)
    print(f"[{tag}] train tiles={len(train_ds)} val tiles={len(val_ds)} | fg ratio={fg:.3f} "
          f"pos_weight={seg_pos_weight:.2f} cls_weights={[round(w, 3) for w in cls_weights]}")

    model = build_model(args).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                     patience=args.lr_patience, min_lr=1e-6)

    history = {k: [] for k in ("train_loss", "val_loss", "val_dice", "val_iou", "val_acc", "val_f1", "lr")}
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

    print("=" * 70 + f"\nTRAINING [{tag}] {args.arch_name} {args.tile}x{args.tile} | CLAHE={use_clahe} aug={use_aug} | "
          f"epochs {start_epoch}..{epochs} | device={device}\n" + "=" * 70)
    epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running = 0.0
        for imgs, masks, labels in tqdm(train_loader, desc=f"[{tag}] epoch {epoch}/{epochs}", leave=False):
            imgs, masks, labels = imgs.to(device), masks.to(device), labels.to(device)
            optimizer.zero_grad()
            seg, cls = model(imgs)
            loss, _, _ = criterion(seg, masks, cls, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running += loss.item()
        train_loss = running / max(len(train_loader), 1)

        res = evaluate(model, val_loader, device, criterion)
        dice, iou = float(np.mean(res["per_sample_dice"])), float(np.mean(res["per_sample_iou"]))
        acc = accuracy_score(res["y_true"], res["y_pred"])
        f1 = f1_score(res["y_true"], res["y_pred"], average="weighted", zero_division=0)
        cm = confusion_matrix(res["y_true"], res["y_pred"], labels=[0, 1])
        for k, v in zip(history, (train_loss, res["loss"], dice, iou, acc, f1, optimizer.param_groups[0]["lr"])):
            history[k].append(float(v))

        combined = 0.6 * dice + 0.4 * acc
        best_combined = 0.6 * best["dice"] + 0.4 * best["acc"]
        print(f"[{tag}] epoch {epoch:3d}/{epochs} | loss {train_loss:.4f}/{res['loss']:.4f} | "
              f"dice {dice:.4f} iou {iou:.4f} acc {acc * 100:.1f}% f1 {f1:.4f} | lr {optimizer.param_groups[0]['lr']:.1e} | "
              f"cm {cm.tolist()}")
        if combined > best_combined:
            best = {"dice": dice, "acc": acc, "f1": f1}
            patience_counter = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "metrics": best}, best_path)
            print(f"   * new best (dice {dice:.4f}, acc {acc * 100:.1f}%)")
        else:
            patience_counter += 1
        scheduler.step(combined)
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "history": history, "best_metrics": best,
                    "patience_counter": patience_counter}, last_path)
        if epoch % 10 == 0:
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(), "history": history}, ckpt_dir / f"{tag}_epoch_{epoch:03d}.pth")
        if epoch == 1 or epoch % 10 == 0:
            save_prediction_grid(model, val_ds, out_dir / "vis" / f"{tag}_epoch_{epoch}.png", device)
        if patience_counter >= args.patience:
            print(f"   early stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
            break

    if not best_path.exists():   # e.g. resumed after the last epoch was already trained
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "metrics": best}, best_path)
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    print(f"[{tag}] best checkpoint: epoch {ck['epoch']} | dice {ck['metrics']['dice']:.4f} acc {ck['metrics']['acc']:.4f}")
    M.save_json(history, out_dir / f"history_{tag}.json")
    M.plot_history(history, out_dir / f"curves_{tag}.png", f"{args.arch_name} [{tag}]")
    save_prediction_grid(model, val_ds, out_dir / "vis" / f"{tag}_final.png", device, n=5)
    return model, history


def evaluate_split(args, model, tiles_root, df, device, use_clahe):
    """Full evaluation (pixel + region + tile level) of the best model on one split."""
    ds = GanglionDataset(df, tiles_root, args.tile, use_clahe, False)
    res = evaluate(model, make_loader(ds, args, False, device), device, detect=True)
    res["groups"] = df["group_id"].tolist()
    return res


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p)
    g = p.add_argument_group("U-Net")
    g.add_argument("--arch", choices=["resnet50", "unet"], default="resnet50",
                   help="resnet50 = U-Net decoder on ImageNet ResNet-50; unet = classic U-Net from scratch")
    g.add_argument("--tile", type=int, default=128)
    g.add_argument("--stride", type=int, default=96)
    g.add_argument("--epochs", type=int, default=None, help="default: 50 (resnet50) / 250 (unet), as in Table 7")
    g.add_argument("--batch-size", type=int, default=16)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--patience", type=int, default=30, help="early-stopping patience (epochs)")
    g.add_argument("--lr-patience", type=int, default=15)
    g.add_argument("--clahe", action="store_true", help="main run: apply CLAHE")
    g.add_argument("--no-aug", action="store_true", help="main run: disable augmentation")
    g.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet weights (random init)")
    args = p.parse_args()
    args.arch_name = "U-Net + ResNet50" if args.arch == "resnet50" else "U-Net (classic)"
    if args.epochs is None:
        args.epochs = 50 if args.arch == "resnet50" else 250
    return args


def main():
    args = parse_args()
    ws = C.make_workspace(args.data_root, args.work_dir, args.output_dir)
    device = C.resolve_device(args.device)
    C.seed_everything(args.seed)
    out_dir = ws.output_dir / ("unet_resnet50" if args.arch == "resnet50" else "unet_plain")
    M.save_run_config(out_dir, args, "ablation" if args.ablation else "main")
    epochs = 1 if args.smoke else args.epochs
    if args.smoke:
        args.workers, args.batch_size = 0, 4

    split = D.build_split_index(ws, **C.split_kwargs(args))
    tiles = D.generate_tiles(ws, split, args.tile, args.stride, force=args.force_prepare)
    root = D.tiles_root(ws, args.tile, args.stride)
    tiles = tiles.merge(split[["image_name", "group_id"]].drop_duplicates(), on="image_name", how="left")
    train_df, val_df, test_df = (tiles[tiles.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if args.smoke:
        train_df, val_df, test_df = (D.subsample(d, n, args.seed) for d, n in ((train_df, 64), (val_df, 32), (test_df, 32)))
        out_dir = out_dir / "_smoke"
    if len(test_df) == 0:
        print("WARNING: no test split (--test-fraction 0) -> reporting on the VALIDATION split, which was also used "
              "for model selection (optimistic).")
        test_df = val_df
    print(f"device={device} | tiles: train={len(train_df)} val={len(val_df)} test={len(test_df)} "
          f"(slides: {train_df.group_id.nunique()}/{val_df.group_id.nunique()}/{test_df.group_id.nunique()})")

    def run(tag, clahe, aug, resume=False):
        model, _hist = train_one(args, root, train_df, val_df, device, out_dir, tag, clahe, aug, epochs, resume)
        res_val = evaluate_split(args, model, root, val_df, device, clahe)
        res_test = evaluate_split(args, model, root, test_df, device, clahe)
        M.save_report(f"{args.arch_name} [{tag}] -- VALIDATION split", res_val, out_dir, tag + "_val")
        M.save_report(f"{args.arch_name} [{tag}] -- TEST split (reported)", res_test, out_dir, tag + "_test")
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

