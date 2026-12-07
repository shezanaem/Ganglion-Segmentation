"""Repairs train_unet.py / train_maskrcnn.py / train_fasterrcnn.py (removes a stray `test_df` argument). Run from the project folder."""
import sys

def edit(path, pairs):
    s = open(path).read()
    if "val_df, test_df, device," not in s:
        print(f"{path}: already fixed"); return
    for old, new in pairs:
        if s.count(old) != 1:
            sys.exit(f"{path}: expected text not found exactly once:\n  {old[:80]}")
        s = s.replace(old, new)
    open(path, "w").write(s); print(f"{path}: fixed")

edit("train_unet.py", [
 ("def train_one(args, tiles_root, train_df, val_df, test_df, device,", "def train_one(args, tiles_root, train_df, val_df, device,"),
 ("    test_ds = GanglionDataset(test_df, tiles_root, args.tile, use_clahe, False)\n", ""),
 ("    test_loader = make_loader(test_ds, args, False, device)\n", ""),
 (" val tiles={len(val_ds)} test tiles={len(test_ds)} | fg ratio", " val tiles={len(val_ds)} | fg ratio")])
edit("train_maskrcnn.py", [
 ("def train_one(args, root, instances, train_df, val_df, test_df, device,", "def train_one(args, root, instances, train_df, val_df, device,"),
 ("    test_ds = InstanceDataset(test_df, root, instances, use_clahe, False)\n", ""),
 ("    test_loader = DataLoader(test_ds, shuffle=False, **kw)\n", ""),
 (" val tiles={len(val_ds)} test tiles={len(test_ds)}\")", " val tiles={len(val_ds)}\")")])
edit("train_fasterrcnn.py", [
 ("def train_one(args, root, train_df, val_df, test_df, device,", "def train_one(args, root, train_df, val_df, device,"),
 ("    train_ds, val_ds, test_ds = mk(train_df, use_clahe, use_aug), mk(val_df, use_clahe, False), mk(test_df, use_clahe, False)\n",
  "    train_ds, val_ds = mk(train_df, use_clahe, use_aug), mk(val_df, use_clahe, False)\n"),
 ("    test_loader = DataLoader(test_ds, shuffle=False, **kw)\n", ""),
 (" val patches={len(val_ds)} test patches={len(test_ds)}\")", " val patches={len(val_ds)}\")")])

