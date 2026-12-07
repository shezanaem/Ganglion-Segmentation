#!/usr/bin/env python
"""Checks that Python packages, GPU and the dataset path are all OK:  python check_env.py"""
import importlib
import platform
import sys

print(f"Python {sys.version.split()[0]} on {platform.system()}")
ok = True
for mod in ["numpy", "cv2", "pandas", "sklearn", "scipy", "matplotlib", "tqdm", "yaml", "torch", "torchvision", "ultralytics"]:
    try:
        m = importlib.import_module(mod)
        print(f"  [ok]      {mod:12s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  [MISSING] {mod:12s} -> {type(e).__name__}: {e}")

try:
    import torch
    if torch.cuda.is_available():
        print(f"\nGPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")
    else:
        print("\nGPU: not available -> training will run on CPU (very slow for Mask R-CNN / Faster R-CNN; use --smoke to test)")
except Exception:  # noqa: BLE001
    pass

try:
    from ganglion import config as C
    ws = C.make_workspace()
    n_img = sum(1 for _ in ws.image_dir.iterdir())
    n_lbl = sum(1 for _ in ws.label_dir.glob("*.txt"))
    print(f"\nDataset OK: {ws.data_root}\n  images: {n_img} | label files: {n_lbl}")
except FileNotFoundError as e:
    ok = False
    print(f"\nDataset problem:\n{e}")
print("\nEverything looks good." if ok else "\nFix the items above, then re-run.")

