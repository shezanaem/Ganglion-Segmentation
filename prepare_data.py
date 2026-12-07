#!/usr/bin/env python
"""Build (and inspect) everything the training scripts need, without training.

    python prepare_data.py --inspect          # class statistics + split summary
    python prepare_data.py --all              # split + tiles for every model

The training scripts call the same functions automatically, so running this
first is optional -- it is just a quick way to confirm the dataset path works.
"""
import argparse

from ganglion import config as C
from ganglion import data as D


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p)
    p.add_argument("--inspect", action="store_true", help="print class / combination statistics")
    p.add_argument("--all", action="store_true", help="also generate U-Net(128/96), Mask R-CNN & YOLO (320/240) tiles and Faster R-CNN patches (320)")
    args = p.parse_args()

    ws = C.make_workspace(args.data_root, args.work_dir, args.output_dir)
    print(f"Dataset : {ws.data_root}\nWork dir: {ws.work_dir}\n")
    if args.inspect:
        D.inspect_labels(ws)
    split = D.build_split_index(ws, **C.split_kwargs(args))
    if args.all:
        D.generate_tiles(ws, split, 128, 96, force=args.force_prepare)
        t320 = D.generate_tiles(ws, split, 320, 240, force=args.force_prepare)
        D.attach_instances(D.tiles_root(ws, 320, 240), t320, force=args.force_prepare)
        D.generate_patches(ws, split, 320, force=args.force_prepare)
    print("Done.")


if __name__ == "__main__":
    main()

