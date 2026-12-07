"""Paths, seeds, device helpers and the CLI arguments shared by every script.

Nothing in this file needs torch at import time, so the data-preparation code
can be used (and tested) without a GPU stack installed.
"""
from __future__ import annotations

import argparse
import os
import platform
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # tqdm is in requirements.txt, but never let a progress bar break a run
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, **_kwargs):
        return iterable if iterable is not None else []

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_FOLDER_NAME = "GANGLION CELLS DETECTION.v5i.yolov12"

# Where the unzipped dataset is expected by default:
#   <project>/dataset/GANGLION CELLS DETECTION.v5i.yolov12/entireimages/{images,labels}
# Override with --data-root or the GANGLION_DATA environment variable.
DEFAULT_DATA_ROOT = Path(os.environ.get("GANGLION_DATA", PROJECT_ROOT / "dataset" / DATASET_FOLDER_NAME))

SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15


@dataclass
class Workspace:
    data_root: Path
    image_dir: Path
    label_dir: Path
    work_dir: Path      # generated tiles / splits / yolo datasets (safe to delete)
    output_dir: Path    # checkpoints, reports, figures


def _find_entireimages(candidate: Path) -> Path | None:
    """Accept the dataset root, its parent, or the 'entireimages' folder itself."""
    options = [
        candidate,
        candidate / DATASET_FOLDER_NAME,
        candidate.parent if candidate.name == "entireimages" else candidate,
    ]
    for opt in options:
        if (opt / "entireimages" / "images").is_dir():
            return opt
    return None


def make_workspace(data_root: str | os.PathLike | None = None,
                   work_dir: str | os.PathLike | None = None,
                   output_dir: str | os.PathLike | None = None) -> Workspace:
    candidate = Path(data_root) if data_root else DEFAULT_DATA_ROOT
    root = _find_entireimages(candidate)
    if root is None:
        raise FileNotFoundError(
            f"Dataset not found at: {candidate}\n"
            f"Unzip GANGLION_CELLS_DETECTION_v5i_yolov12.zip so that this exists:\n"
            f"  {PROJECT_ROOT / 'dataset' / DATASET_FOLDER_NAME / 'entireimages' / 'images'}\n"
            f"or pass --data-root <folder containing 'entireimages'> (or set GANGLION_DATA)."
        )
    work = Path(work_dir) if work_dir else PROJECT_ROOT / "work"
    out = Path(output_dir) if output_dir else PROJECT_ROOT / "outputs"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    return Workspace(root, root / "entireimages" / "images", root / "entireimages" / "labels", work, out)


def default_workers() -> int:
    # Windows uses 'spawn' for DataLoader workers (slower start-up, needs the
    # `if __name__ == "__main__"` guard that every script here has).
    return 2 if platform.system() == "Windows" else 4


def resolve_device(requested: str = "auto") -> str:
    """Returns 'cuda' or 'cpu'."""
    if requested in ("cuda", "cpu"):
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def add_common_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    g = p.add_argument_group("common")
    g.add_argument("--data-root", default=None, help="folder that contains 'entireimages/' (default: ./dataset/...)")
    g.add_argument("--work-dir", default=None, help="generated data folder (default: ./work)")
    g.add_argument("--output-dir", default=None, help="results folder (default: ./outputs)")
    g.add_argument("--mixed-policy", choices=["diseased", "drop"], default="diseased",
                   help="images that contain BOTH diseased and non-diseased polygons: "
                        "'diseased' = label them diseased (paper rule, keeps all 955 images); "
                        "'drop' = discard them (what the old U-Net/Mask R-CNN/YOLO notebooks did)")
    g.add_argument("--seed", type=int, default=SEED)
    g.add_argument("--val-fraction", type=float, default=VAL_FRACTION, help="share of slides/patients used for model selection")
    g.add_argument("--test-fraction", type=float, default=TEST_FRACTION,
                   help="share of slides/patients held out for the FINAL reported numbers (0 = no test set, not recommended)")
    g.add_argument("--patient-map", default=None,
                   help="CSV with columns source_id,patient_id (see dataset_audit.py --write-patient-template). "
                        "With it the split is PATIENT-level; without it it is slide-level.")
    g.add_argument("--workers", type=int, default=default_workers(), help="DataLoader workers (use 0 if you hit Windows errors)")
    g.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    g.add_argument("--smoke", action="store_true", help="tiny 1-epoch run on a few tiles, just to check that everything works")
    g.add_argument("--force-prepare", action="store_true", help="rebuild tiles / split even if they already exist")
    g.add_argument("--ablation", action="store_true", help="run the CLAHE / augmentation ablation instead of the single main run")
    g.add_argument("--arms", nargs="+", default=["baseline", "clahe", "aug", "both"],
                   choices=["baseline", "clahe", "aug", "both"], help="ablation arms to train")
    g.add_argument("--resume", action="store_true", help="continue the main run from outputs/<model>/checkpoints/last_*.pth")
    return p


ARM_FLAGS = {  # arm -> (use_clahe, use_augment)
    "baseline": (False, False),
    "clahe": (True, False),
    "aug": (False, True),
    "both": (True, True),
}


def split_kwargs(args) -> dict:
    """Arguments of data.build_split_index taken from the parsed CLI."""
    return dict(mixed_policy=args.mixed_policy, seed=args.seed, val_fraction=args.val_fraction,
                test_fraction=args.test_fraction, patient_map=args.patient_map, force=args.force_prepare)

