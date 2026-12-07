"""Data pipeline shared by all four models.

Replaces the copy-pasted "inspect -> split -> mask -> tile" cells of the old
notebooks. Everything here is plain numpy / OpenCV / pandas (no torch).

Most important change versus the notebooks
------------------------------------------
The Roboflow export contains 955 files but only ~330 distinct source images:
every original slide appears 3 times (``NAME_jpg.rf.<hash>.jpg``, one hash per
augmentation). The old notebooks split *tiles* at random, and tiles overlap by
75 %, so near-identical pixels ended up in both train and validation. Here the
split is done **by source image** (all augmented copies and all tiles of one
slide stay on the same side), once, and is shared by all four models so their
numbers are directly comparable.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Workspace, tqdm

CLASS_NAMES = {
    0: "0",
    1: "GANGLION-CELLS-AND-NERVES",
    2: "GANGLION-CELLS-non diseased",
    3: "diseased",
    4: "non diseased",
}
DISEASED_IDS = {1, 3}
NON_DISEASED_IDS = {2, 4}
CATEGORIES = ["diseased", "non_diseased"]
CAT_TO_LABEL = {"diseased": 0, "non_diseased": 1}   # 0 = diseased (positive class), 1 = non-diseased
IMG_EXTS = (".png", ".jpg", ".jpeg")

_SOURCE_RE = re.compile(r"_(?:jpg|jpeg|png)\.rf\.|\.rf\.", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# labels
# --------------------------------------------------------------------------- #
def source_id(filename: str) -> str:
    """'GANGLION-CELLS-201_jpg.rf.4367d5...jpg' -> 'GANGLION-CELLS-201'."""
    return _SOURCE_RE.split(Path(filename).name, maxsplit=1)[0]


def read_polygons(label_path: Path) -> list[tuple[int, np.ndarray]]:
    """Returns [(class_id, Nx2 array of NORMALISED xy)] for every annotation line.

    The Roboflow export mixes two formats:
      * polygon rows  ``cls x1 y1 x2 y2 x3 y3 ...``  (>= 3 points)
      * box rows      ``cls cx cy w h``             (41 files, 62 lines -- slides
                                                       GANGLION-CELLS-201/202/210)
    The old notebooks read the box rows as 2-point "polygons" (a 1-px line, or
    skipped them entirely), so those slides had no usable annotation. Box rows
    are converted to 4-corner rectangles here.
    """
    polys: list[tuple[int, np.ndarray]] = []
    if not Path(label_path).exists():
        return polys
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 5:                                   # YOLO box -> rectangle
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                x0, x1 = max(cx - bw / 2, 0.0), min(cx + bw / 2, 1.0)
                y0, y1 = max(cy - bh / 2, 0.0), min(cy + bh / 2, 1.0)
                if x1 > x0 and y1 > y0:
                    polys.append((int(parts[0]), np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])))
            elif len(parts) >= 7 and (len(parts) - 1) % 2 == 0:   # polygon with >= 3 points
                polys.append((int(parts[0]), np.asarray(parts[1:], dtype=np.float64).reshape(-1, 2)))
    return polys


def route_category(class_ids: set[int], mixed_policy: str = "diseased") -> str | None:
    has_d = bool(class_ids & DISEASED_IDS)
    has_n = bool(class_ids & NON_DISEASED_IDS)
    if has_d and has_n:
        return "diseased" if mixed_policy == "diseased" else None
    if has_d:
        return "diseased"
    if has_n:
        return "non_diseased"
    return None


def polygons_to_mask(polys, w: int, h: int, value: int = 255) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    for _cls, coords in polys:
        pts = np.round(coords * np.array([w, h])).astype(np.int32)
        cv2.fillPoly(mask, [pts], value)
    return mask


# --------------------------------------------------------------------------- #
# leakage-free split (train / validation / test)
# --------------------------------------------------------------------------- #
def load_patient_map(path) -> dict[str, str] | None:
    """metadata CSV with columns source_id,patient_id  ->  {source_id: patient_id}."""
    if path is None or not Path(path).exists():
        return None
    m = pd.read_csv(path, dtype=str)
    if not {"source_id", "patient_id"} <= set(m.columns):
        raise ValueError(f"{path} needs the columns 'source_id' and 'patient_id'")
    m = m.dropna(subset=["patient_id"])
    m = m[m["patient_id"].str.strip() != ""]
    return dict(zip(m["source_id"], m["patient_id"]))


def build_split_index(ws: Workspace, mixed_policy: str = "diseased", seed: int = 42,
                      val_fraction: float = 0.15, test_fraction: float = 0.15,
                      patient_map=None, force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """One row per usable image: image_name, source_id, group_id, category, label, split.

    split in {train, val, test} (no 'test' rows if test_fraction == 0). The unit that is kept
    together is the PATIENT if `patient_map` (CSV path with source_id,patient_id, or a dict) is
    given, else the SOURCE SLIDE (all Roboflow copies of one slide share `source_id`).
    Stratified by diseased / non-diseased at the group level; deterministic and cached.
    """
    pmap = load_patient_map(patient_map) if not isinstance(patient_map, dict) else (patient_map or None)
    group_by = "patient" if pmap else "slide"
    if val_fraction <= 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("need val_fraction > 0, test_fraction >= 0 and val + test < 1")
    train_fraction = 1.0 - val_fraction - test_fraction
    cache = ws.work_dir / "split" / (f"split_{mixed_policy}_seed{seed}_{int(round(train_fraction * 100))}-"
                                     f"{int(round(val_fraction * 100))}-{int(round(test_fraction * 100))}_{group_by}.csv")
    if cache.exists() and not force:
        df = pd.read_csv(cache)
        if verbose:
            _print_split_summary(df, group_by)
        return df

    rows = []
    n_ignored = 0
    for img_path in sorted(p for p in ws.image_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
        polys = read_polygons(ws.label_dir / (img_path.stem + ".txt"))
        cat = route_category({c for c, _ in polys}, mixed_policy)
        if cat is None:
            n_ignored += 1
            continue
        rows.append({"image_name": img_path.name, "source_id": source_id(img_path.name),
                     "category": cat, "label": CAT_TO_LABEL[cat], "n_polygons": len(polys)})
    if not rows:
        raise RuntimeError(f"No usable images/labels found in {ws.image_dir} / {ws.label_dir}")
    df = pd.DataFrame(rows)

    if pmap:
        missing = sorted(set(df["source_id"]) - set(pmap))
        if missing:
            raise ValueError(f"{len(missing)} source_id values have no patient_id in the patient map, e.g. {missing[:5]}")
        df["group_id"] = df["source_id"].map(pmap)
    else:
        df["group_id"] = df["source_id"]

    # group level: a group is 'diseased' if any of its images is
    groups = (df.groupby("group_id")["category"]
                .agg(lambda s: "diseased" if (s == "diseased").any() else "non_diseased").reset_index())

    def _split(ids, cats, test_size):
        strat = cats if cats.value_counts().min() >= 2 and len(ids) * test_size >= cats.nunique() else None
        return train_test_split(ids, test_size=test_size, random_state=seed, stratify=strat)

    if test_fraction > 0:
        rest_ids, test_ids = _split(groups["group_id"], groups["category"], test_fraction)
    else:
        rest_ids, test_ids = groups["group_id"], []
    rest = groups[groups["group_id"].isin(rest_ids)]
    train_ids, val_ids = _split(rest["group_id"], rest["category"], val_fraction / (1.0 - test_fraction))
    group_split = {g: "train" for g in train_ids} | {g: "val" for g in val_ids} | {g: "test" for g in test_ids}
    df["split"] = df["group_id"].map(group_split)
    sets = [set(df[df.split == s].group_id) for s in ("train", "val", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "group leakage!"
    assert df.groupby("source_id")["split"].nunique().max() == 1, "a slide straddles two splits!"

    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    if verbose:
        print(f"Images ignored by routing policy '{mixed_policy}': {n_ignored}")
        _print_split_summary(df, group_by)
    return df


def _print_split_summary(df: pd.DataFrame, group_by: str = "slide") -> None:
    unit = "PATIENT" if group_by == "patient" else "SOURCE SLIDE"
    print(f"\nSplit summary -- unit kept together: {unit}")
    if group_by != "patient":
        print("  (no patient map supplied: this is slide-level splitting. Add metadata/patient_map.csv for a patient-level split.)")
    t = df.groupby(["split", "category"]).agg(images=("image_name", "count"), groups=("group_id", "nunique")).unstack(0)
    print(t.to_string(), "\n")


def export_manifest(split_df: pd.DataFrame, path, anonymize: bool = True, private_map_path=None) -> pd.DataFrame:
    """Writes the split manifest. With anonymize=True the original file names (which in this dataset
    contain person-like prefixes) are replaced by neutral codes IMG-/SLIDE-/GROUP-xxxx, so the
    manifest can be released. The code <-> original-name lookup goes to `private_map_path`
    (keep it PRIVATE, never publish it)."""
    df = split_df.sort_values("image_name").reset_index(drop=True).copy()
    if not anonymize:
        df.to_csv(path, index=False)
        return df
    img_code = {n: f"IMG-{i + 1:04d}" for i, n in enumerate(df["image_name"])}
    slide_code = {n: f"SLIDE-{i + 1:03d}" for i, n in enumerate(sorted(df["source_id"].unique()))}
    group_code = {n: f"GROUP-{i + 1:03d}" for i, n in enumerate(sorted(df["group_id"].unique()))}
    out = pd.DataFrame({"image_code": df["image_name"].map(img_code), "slide_code": df["source_id"].map(slide_code),
                        "split_group_code": df["group_id"].map(group_code), "category": df["category"],
                        "label": df["label"], "split": df["split"]})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    if private_map_path is not None:
        Path(private_map_path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"image_code": out["image_code"], "image_name": df["image_name"],
                      "slide_code": out["slide_code"], "source_id": df["source_id"],
                      "split_group_code": out["split_group_code"], "group_id": df["group_id"]}).to_csv(private_map_path, index=False)
    return out


def inspect_labels(ws: Workspace) -> None:
    """The 'Inspect YOLO polygon labels' cell of the old notebooks."""
    from collections import Counter
    combos, per_class = Counter(), Counter()
    files = sorted(ws.label_dir.glob("*.txt"))
    for lf in files:
        ids = {c for c, _ in read_polygons(lf)}
        if ids:
            combos[tuple(sorted(ids))] += 1
            per_class.update(ids)
    print(f"Found {len(files)} annotation files.\n\n=== Per-class image counts ===")
    for c, n in sorted(per_class.items()):
        print(f"  class {c} ({CLASS_NAMES.get(c, '?')}): {n} images")
    print("\n=== Per-combination counts ===")
    for combo, n in sorted(combos.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {combo} -> {[CLASS_NAMES.get(c) for c in combo]}: {n} images")


# --------------------------------------------------------------------------- #
# image helpers
# --------------------------------------------------------------------------- #
def apply_clahe(img_rgb: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """CLAHE on the L channel of LAB space (RGB in, RGB out)."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def read_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return m


def _write_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise IOError(f"Could not write {path}")


def _find_contours(mask_bin: np.ndarray):
    res = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return res[-2]  # works for both the 2-tuple (>=4.x) and the old 3-tuple return


# --------------------------------------------------------------------------- #
# overlapping tiles (U-Net, Mask R-CNN, YOLOv8)
# --------------------------------------------------------------------------- #
def tiles_root(ws: Workspace, tile_size: int, stride: int) -> Path:
    return ws.work_dir / f"tiles_{tile_size}_s{stride}"


def generate_tiles(ws: Workspace, split_df: pd.DataFrame, tile_size: int, stride: int,
                   force: bool = False) -> pd.DataFrame:
    """Cuts every image (+ its polygon mask) into tile_size x tile_size tiles.

    Tiles without any foreground are skipped (same as the notebooks). Returns /
    caches tiles.csv with columns: tile_id, img_path, mask_path (relative to the
    tiles root), image_name, source_id, category, label, split, y, x.
    """
    root = tiles_root(ws, tile_size, stride)
    csv = root / "tiles.csv"
    cached_ok = csv.exists() and not force
    if cached_ok:
        cached = pd.read_csv(csv)
        # cache is only valid if it was built from the same split
        if set(cached["image_name"]) <= set(split_df["image_name"]) and \
           cached.drop_duplicates("image_name").set_index("image_name")["split"].to_dict() == \
           split_df[split_df.image_name.isin(cached.image_name)].set_index("image_name")["split"].to_dict():
            return cached
        print("Cached tiles were built from a different split -> rebuilding.")
    if root.exists():
        shutil.rmtree(root)

    rows = []
    for r in tqdm(list(split_df.itertuples(index=False)), desc=f"Tiling {tile_size}/{stride}"):
        img = cv2.imread(str(ws.image_dir / r.image_name))
        if img is None:
            print(f"  ! unreadable image skipped: {r.image_name}")
            continue
        h, w = img.shape[:2]
        if h < tile_size or w < tile_size:
            continue
        stem = Path(r.image_name).stem
        polys = read_polygons(ws.label_dir / (stem + ".txt"))
        mask = polygons_to_mask(polys, w, h)
        for y in range(0, h - tile_size + 1, stride):
            for x in range(0, w - tile_size + 1, stride):
                m_tile = mask[y:y + tile_size, x:x + tile_size]
                if not m_tile.any():
                    continue
                rel = Path(r.category) / stem
                tid = f"{stem}__y{y}_x{x}"
                _write_png(root / rel / f"tile_{y}_{x}_img.png", img[y:y + tile_size, x:x + tile_size])
                _write_png(root / rel / f"tile_{y}_{x}_mask.png", m_tile)
                rows.append({"tile_id": tid,
                             "img_path": (rel / f"tile_{y}_{x}_img.png").as_posix(),
                             "mask_path": (rel / f"tile_{y}_{x}_mask.png").as_posix(),
                             "image_name": r.image_name, "source_id": r.source_id,
                             "category": r.category, "label": r.label, "split": r.split, "y": y, "x": x})
    df = pd.DataFrame(rows)
    df.to_csv(csv, index=False)
    print(f"Tiles: {len(df)} total | " + " | ".join(
        f"{s}: {(df.split == s).sum()}" for s in ("train", "val", "test")))
    return df


def mask_to_instances(mask_bin: np.ndarray, min_area: float = 4.0, eps_frac: float = 0.005) -> list[dict]:
    """Each external contour of a binary tile mask = one instance.

    Returns [{'seg': [x1,y1,x2,y2,...], 'bbox': [x0,y0,x1,y1], 'area': float}].
    (Uses OpenCV only; the old notebooks used shapely just for area / validity.)
    """
    out = []
    for cnt in _find_contours(mask_bin):
        if len(cnt) < 3:
            continue
        cnt = cnt.reshape(-1, 2)
        approx = cv2.approxPolyDP(cnt, eps_frac * cv2.arcLength(cnt, True), True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        area = float(cv2.contourArea(approx.astype(np.float32)))
        if area < min_area:
            continue
        x0, y0 = approx.min(axis=0)
        x1, y1 = approx.max(axis=0)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        out.append({"seg": approx.flatten().astype(int).tolist(),
                    "bbox": [int(x0), int(y0), int(x1), int(y1)], "area": area})
    return out


def boxes_from_mask(mask01: np.ndarray, min_area: float = 4.0) -> np.ndarray:
    """Connected regions of a binary mask -> Nx4 float array of [x0, y0, x1, y1] boxes."""
    inst = mask_to_instances((np.asarray(mask01) > 0).astype(np.uint8) * 255, min_area=min_area)
    return np.array([i["bbox"] for i in inst], dtype=np.float32).reshape(-1, 4)


def attach_instances(root: Path, tiles_df: pd.DataFrame, force: bool = False):
    """Computes (and caches) per-tile instances. Tiles with no valid instance are dropped.

    Returns (filtered_df, {tile_id: [instance, ...]}).
    """
    cache = root / "instances.json"
    if cache.exists() and not force:
        with open(cache) as f:
            inst = json.load(f)
        if set(tiles_df["tile_id"]) <= set(inst):
            keep = tiles_df["tile_id"].map(lambda t: len(inst.get(t, [])) > 0)
            return tiles_df[keep].reset_index(drop=True), inst
    inst = {}
    for r in tqdm(list(tiles_df.itertuples(index=False)), desc="Extracting instances"):
        m = read_mask(root / r.mask_path)
        inst[r.tile_id] = mask_to_instances((m > 127).astype(np.uint8) * 255)
    with open(cache, "w") as f:
        json.dump(inst, f)
    keep = tiles_df["tile_id"].map(lambda t: len(inst[t]) > 0)
    print(f"Tiles with >=1 valid instance: {int(keep.sum())}/{len(tiles_df)}")
    return tiles_df[keep].reset_index(drop=True), inst


def subsample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n=n, random_state=seed).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# non-overlapping patches with clipped per-instance polygons (Faster R-CNN)
# --------------------------------------------------------------------------- #
def _clip_edge(poly: np.ndarray, axis: int, value: float, keep_greater: bool) -> np.ndarray:
    out = []
    n = len(poly)
    for i in range(n):
        cur, prev = poly[i], poly[i - 1]
        cur_in = cur[axis] >= value if keep_greater else cur[axis] <= value
        prev_in = prev[axis] >= value if keep_greater else prev[axis] <= value
        if cur_in != prev_in:
            t = (value - prev[axis]) / (cur[axis] - prev[axis])
            out.append(prev + t * (cur - prev))
        if cur_in:
            out.append(cur)
    return np.asarray(out, dtype=np.float64).reshape(-1, 2)


def clip_polygon_to_rect(poly: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray | None:
    """Sutherland-Hodgman clip of a polygon to an axis-aligned rectangle (no shapely needed)."""
    p = np.asarray(poly, dtype=np.float64)
    for axis, value, keep_greater in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if len(p) < 3:
            return None
        p = _clip_edge(p, axis, value, keep_greater)
    return p if len(p) >= 3 else None


def _poly_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def patches_root(ws: Workspace, patch_size: int) -> Path:
    return ws.work_dir / f"patches_{patch_size}"


def generate_patches(ws: Workspace, split_df: pd.DataFrame, patch_size: int = 320, force: bool = False) -> pd.DataFrame:
    """Non-overlapping grid; per-instance polygons clipped to each patch.

    Writes <root>/<cat>/{images,masks,instances}/ and patches.csv. Patches that
    contain no annotation are kept (as in the original Faster R-CNN notebook).
    """
    root = patches_root(ws, patch_size)
    csv = root / "patches.csv"
    if csv.exists() and not force:
        cached = pd.read_csv(csv)
        if cached.drop_duplicates("image_name").set_index("image_name")["split"].to_dict() == \
           split_df[split_df.image_name.isin(cached.image_name)].set_index("image_name")["split"].to_dict() \
           and set(cached.image_name) == set(split_df.image_name):
            return cached
        print("Cached patches were built from a different split -> rebuilding.")
    if root.exists():
        shutil.rmtree(root)

    rows = []
    for r in tqdm(list(split_df.itertuples(index=False)), desc=f"Patching {patch_size}"):
        img = cv2.imread(str(ws.image_dir / r.image_name))
        if img is None:
            print(f"  ! unreadable image skipped: {r.image_name}")
            continue
        h, w = img.shape[:2]
        stem = Path(r.image_name).stem
        polys = [coords * np.array([w, h]) for _c, coords in read_polygons(ws.label_dir / (stem + ".txt"))]
        for ri in range(h // patch_size):
            for ci in range(w // patch_size):
                y0, x0 = ri * patch_size, ci * patch_size
                mask = np.zeros((patch_size, patch_size), dtype=np.uint8)
                instances = []
                for poly in polys:
                    clipped = clip_polygon_to_rect(poly, x0, y0, x0 + patch_size, y0 + patch_size)
                    if clipped is None or _poly_area(clipped) < 4:
                        continue
                    local = clipped - np.array([x0, y0])
                    local = np.clip(local, 0, patch_size)
                    cv2.fillPoly(mask, [np.round(local).astype(np.int32)], 255)
                    bx0, by0 = local.min(axis=0)
                    bx1, by1 = local.max(axis=0)
                    instances.append({"bbox": [float(bx0), float(by0), float(bx1), float(by1)]})
                name = f"{stem}_r{ri}_c{ci}"
                base = Path(r.category)
                _write_png(root / base / "images" / f"{name}.png", img[y0:y0 + patch_size, x0:x0 + patch_size])
                _write_png(root / base / "masks" / f"{name}.png", mask)
                (root / base / "instances").mkdir(parents=True, exist_ok=True)
                with open(root / base / "instances" / f"{name}.json", "w") as f:
                    json.dump(instances, f)
                rows.append({"patch_id": f"{r.category}/{name}",
                             "img_path": (base / "images" / f"{name}.png").as_posix(),
                             "mask_path": (base / "masks" / f"{name}.png").as_posix(),
                             "inst_path": (base / "instances" / f"{name}.json").as_posix(),
                             "image_name": r.image_name, "source_id": r.source_id,
                             "category": r.category, "label": r.label, "split": r.split})
    df = pd.DataFrame(rows)
    df.to_csv(csv, index=False)
    print(f"Patches: {len(df)} total | " + " | ".join(f"{s}: {(df.split == s).sum()}" for s in ("train", "val", "test")))
    return df


# --------------------------------------------------------------------------- #
# YOLOv8-seg dataset export
# --------------------------------------------------------------------------- #
def export_yolo_dataset(src_root: Path, tiles_df: pd.DataFrame, instances: dict, dest_root: Path,
                        tile_size: int, use_clahe: bool = False, force: bool = False) -> Path:
    """Writes images/{train,val}, labels/{train,val} and data.yaml. Returns data.yaml path."""
    import yaml

    yaml_path = dest_root / "data.yaml"
    marker = dest_root / ".complete"
    if marker.exists() and not force and yaml_path.exists():
        n_have = sum(1 for _ in (dest_root / "images").rglob("*.png"))
        if n_have == len(tiles_df):
            return yaml_path
    if dest_root.exists():
        shutil.rmtree(dest_root)

    for r in tqdm(list(tiles_df.itertuples(index=False)), desc=f"Export YOLO{' +CLAHE' if use_clahe else ''}"):
        name = r.tile_id
        img_dst = dest_root / "images" / r.split / f"{name}.png"
        if use_clahe:
            rgb = apply_clahe(read_rgb(src_root / r.img_path))
            _write_png(img_dst, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        else:
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_root / r.img_path, img_dst)
        cls = CAT_TO_LABEL[r.category]
        lines = []
        for inst in instances[r.tile_id]:
            xy = np.asarray(inst["seg"], dtype=np.float64).reshape(-1, 2) / tile_size
            xy = np.clip(xy, 0.0, 1.0)
            lines.append(f"{cls} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in xy))
        lbl_dst = dest_root / "labels" / r.split / f"{name}.txt"
        lbl_dst.parent.mkdir(parents=True, exist_ok=True)
        lbl_dst.write_text("\n".join(lines) + "\n")

    data = {"path": dest_root.resolve().as_posix(), "train": "images/train", "val": "images/val", "test": "images/test",
            "nc": 2, "names": ["diseased", "non_diseased"]}
    if (dest_root / "images" / "test").exists():
        data["test"] = "images/test"
    yaml_path.write_text(yaml.safe_dump(data))
    marker.write_text("ok")
    return yaml_path

