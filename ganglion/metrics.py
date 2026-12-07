"""Evaluation helpers shared by all models (numpy / sklearn / scipy only).

Three explicitly separated evaluation LEVELS (the manuscript must say which one a number belongs to)
--------------------------------------------------------------------------------------------------
1. PIXEL level, per tile/patch -> Dice, IoU.   (pixel-F1 is identical to Dice by definition.)
   Predicted mask = union of all kept predictions; ground truth = union of the expert polygons.
   Faster R-CNN has no mask head: its "mask" is the union of FILLED predicted boxes (a proxy).
2. REGION / INSTANCE level, per tile/patch -> detection precision, recall, F1 at IoU >= 0.5
   (class-agnostic greedy matching of predicted boxes to the boxes of the ground-truth connected
   regions; U-Net predictions are turned into boxes via connected components). Micro-averaged
   (TP/FP/FN summed over all test tiles).
3. TILE / PATCH level -> diseased vs non-diseased classification: accuracy, sensitivity (diseased
   recall), specificity, precision/recall/F1 (macro AND weighted, always reported as complete
   triples), ROC-AUC.

Every classification number is derived from ONE confusion matrix by `classification_stats`, so a
reported F1 can never exceed both the precision and the recall of the same averaging scheme.
(The old notebooks printed weighted-F1 next to macro precision/recall, which CAN produce
"F1 > precision and recall".)

Confidence intervals: percentile CIs from a CLUSTER bootstrap (whole slides/patients are resampled,
not individual tiles), because tiles of one slide are strongly correlated.

Label convention: 0 = diseased (positive class), 1 = non-diseased, y_prob = P(non-diseased).

An 'evaluation result' (`res`) is a dict of equal-length lists:
    per_sample_dice, per_sample_iou, y_true, y_pred, y_prob
  optional: groups (slide/patient id per sample), det_tp, det_fp, det_fn
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

N_BOOTSTRAP = 1000
RES_KEYS = ("per_sample_dice", "per_sample_iou", "y_true", "y_pred", "y_prob")

DEFINITIONS = {
    "dice_iou": "Pixel level, mean over test tiles. Prediction = union of kept instances/boxes (Faster R-CNN: filled boxes, a proxy); "
                "ground truth = union of expert polygons. Pixel-F1 equals Dice.",
    "detection": "Region level, IoU>=0.5, class-agnostic greedy matching of predicted boxes to boxes of ground-truth connected regions; "
                 "micro-averaged over all test tiles.",
    "classification": "Tile level, diseased (positive) vs non-diseased. Precision/recall/F1 reported for the same averaging scheme (macro or weighted).",
    "ci": "95% percentile CI, cluster bootstrap over slides/patients (1000 resamples).",
}


# --------------------------------------------------------------------------- #
# per-sample helpers
# --------------------------------------------------------------------------- #
def new_result() -> dict:
    return {k: [] for k in RES_KEYS} | {"det_tp": [], "det_fp": [], "det_fn": []}


def dice_iou_from_masks(pred, gt, eps: float = 1e-6) -> tuple[float, float]:
    pred, gt = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float((2 * inter + eps) / (pred.sum() + gt.sum() + eps)), float((inter + eps) / (union + eps))


def vote_label(labels, scores, n_classes: int = 2):
    """Score-weighted vote over 0-based instance labels -> (winner or None, P(label==1))."""
    if len(labels) == 0:
        return None, 0.5
    votes = np.zeros(n_classes)
    for l, s in zip(labels, scores):
        votes[int(l)] += float(s)
    total = votes.sum()
    return int(votes.argmax()), (float(votes[1] / total) if total > 0 else 0.5)


def box_iou_matrix(a, b) -> np.ndarray:
    a, b = np.asarray(a, dtype=float).reshape(-1, 4), np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_instances(pred_boxes, pred_scores, gt_boxes, iou_thr: float = 0.5) -> tuple[int, int, int]:
    """Greedy one-to-one matching by descending score. Returns (TP, FP, FN)."""
    pb = np.asarray(pred_boxes, dtype=float).reshape(-1, 4)
    gb = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    if len(pb) == 0:
        return 0, 0, len(gb)
    order = np.argsort(-np.asarray(pred_scores, dtype=float))
    iou = box_iou_matrix(pb[order], gb)
    taken, tp = set(), 0
    for i in range(len(order)):
        cand = [(iou[i, j], j) for j in range(iou.shape[1]) if j not in taken and iou[i, j] >= iou_thr]
        if cand:
            taken.add(max(cand)[1])
            tp += 1
    return tp, len(pb) - tp, len(gb) - tp


def add_detection(res: dict, pred_boxes, pred_scores, gt_boxes, iou_thr: float = 0.5) -> None:
    tp, fp, fn = match_instances(pred_boxes, pred_scores, gt_boxes, iou_thr)
    res["det_tp"].append(tp); res["det_fp"].append(fp); res["det_fn"].append(fn)


# --------------------------------------------------------------------------- #
# classification statistics from ONE confusion matrix
# --------------------------------------------------------------------------- #
def bootstrap_mean_ci(values, n_boot: int = N_BOOTSTRAP, ci: float = 95, seed: int = 42):
    """(mean, lo, hi) percentile bootstrap CI of the mean of independent values."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(v.mean()), float(lo), float(hi)


def _div(a, b):
    return float(a / b) if b > 0 else 0.0


def classification_stats(c00, c01, c10, c11) -> dict:
    """c_ij = number of samples with true class i and predicted class j (0 = diseased, 1 = non-diseased)."""
    n = c00 + c01 + c10 + c11
    p0, r0 = _div(c00, c00 + c10), _div(c00, c00 + c01)
    p1, r1 = _div(c11, c11 + c01), _div(c11, c11 + c10)
    f0, f1 = _div(2 * p0 * r0, p0 + r0), _div(2 * p1 * r1, p1 + r1)
    s0, s1 = c00 + c01, c10 + c11
    w0, w1 = _div(s0, n), _div(s1, n)
    return {
        "accuracy": _div(c00 + c11, n), "sensitivity": r0, "specificity": r1,
        "precision_macro": (p0 + p1) / 2, "recall_macro": (r0 + r1) / 2, "f1_macro": (f0 + f1) / 2,
        "precision_weighted": w0 * p0 + w1 * p1, "recall_weighted": w0 * r0 + w1 * r1, "f1_weighted": w0 * f0 + w1 * f1,
        "_per_class": {"diseased": {"precision": p0, "recall": r0, "f1": f0, "support": int(s0)},
                       "non_diseased": {"precision": p1, "recall": r1, "f1": f1, "support": int(s1)}},
    }


def detection_stats(tp, fp, fn) -> dict:
    p, r = _div(tp, tp + fp), _div(tp, tp + fn)
    return {"det_precision": p, "det_recall": r, "det_f1": _div(2 * p * r, p + r)}


def _point_stats(arr: dict, idx) -> dict:
    yt, yp = arr["yt"][idx], arr["yp"][idx]
    st = classification_stats(int(((yt == 0) & (yp == 0)).sum()), int(((yt == 0) & (yp == 1)).sum()),
                              int(((yt == 1) & (yp == 0)).sum()), int(((yt == 1) & (yp == 1)).sum()))
    st["dice"] = float(arr["dice"][idx].mean())
    st["iou"] = float(arr["iou"][idx].mean())
    if arr["tp"] is not None:
        st |= detection_stats(arr["tp"][idx].sum(), arr["fp"][idx].sum(), arr["fn"][idx].sum())
    return st


STAT_KEYS = ["dice", "iou", "accuracy", "sensitivity", "specificity",
             "precision_macro", "recall_macro", "f1_macro",
             "precision_weighted", "recall_weighted", "f1_weighted",
             "det_precision", "det_recall", "det_f1"]


def _arrays(res: dict) -> dict:
    n = len(res["y_true"])
    has_det = n > 0 and all(len(res.get(k, [])) == n for k in ("det_tp", "det_fp", "det_fn"))
    return {"yt": np.asarray(res["y_true"], dtype=int), "yp": np.asarray(res["y_pred"], dtype=int),
            "pr": np.asarray(res["y_prob"], dtype=float),
            "dice": np.asarray(res["per_sample_dice"], dtype=float), "iou": np.asarray(res["per_sample_iou"], dtype=float),
            "tp": np.asarray(res["det_tp"]) if has_det else None,
            "fp": np.asarray(res["det_fp"]) if has_det else None,
            "fn": np.asarray(res["det_fn"]) if has_det else None}


def compute_report(res: dict, n_boot: int = N_BOOTSTRAP, seed: int = 42) -> dict:
    arr = _arrays(res)
    n = len(arr["yt"])
    g = res.get("groups")
    groups = np.asarray(g) if g is not None and len(g) == n else np.arange(n)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]

    point = _point_stats(arr, np.arange(n))
    rng = np.random.default_rng(seed)
    picks = [rng.integers(0, len(uniq), len(uniq)) for _ in range(n_boot)]
    boots = [_point_stats(arr, np.concatenate([members[k] for k in pick])) for pick in picks]

    rep: dict = {"n_samples": int(n), "n_groups": int(len(uniq)),
                 "bootstrap": "cluster (slides/patients)" if len(uniq) < n else "per-sample (no group ids given)"}
    for k in STAT_KEYS:
        if k in point:
            v = np.array([b[k] for b in boots])
            rep[k] = (point[k], float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    rep["per_class"] = point["_per_class"]
    rep["confusion_matrix"] = [[int(((arr["yt"] == i) & (arr["yp"] == j)).sum()) for j in (0, 1)] for i in (0, 1)]
    if len(set(arr["yt"].tolist())) > 1:
        rep["roc_auc"] = float(roc_auc_score(arr["yt"], arr["pr"]))
        rep["pr_auc_non_diseased"] = float(average_precision_score(arr["yt"], arr["pr"]))
        aucs = []
        for pick in picks[:300]:
            idx = np.concatenate([members[k] for k in pick])
            if len(set(arr["yt"][idx].tolist())) > 1:
                aucs.append(roc_auc_score(arr["yt"][idx], arr["pr"][idx]))
        rep["roc_auc_ci"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))] if aucs else [float("nan")] * 2
    else:
        rep["roc_auc"] = rep["pr_auc_non_diseased"] = float("nan")
        rep["roc_auc_ci"] = [float("nan")] * 2
    rep["consistency_warnings"] = check_report(rep)
    rep["definitions"] = DEFINITIONS
    return rep


def check_report(rep: dict, tol: float = 1e-9) -> list[str]:
    """F1 must not exceed max(precision, recall) of the same averaging scheme."""
    warns = []
    for pre, rec, f1, name in (("precision_macro", "recall_macro", "f1_macro", "macro"),
                               ("precision_weighted", "recall_weighted", "f1_weighted", "weighted"),
                               ("det_precision", "det_recall", "det_f1", "detection")):
        if pre in rep and f1 in rep and rep[f1][0] > max(rep[pre][0], rep[rec][0]) + tol:
            warns.append(f"{name}: F1 {rep[f1][0]:.4f} > max(P {rep[pre][0]:.4f}, R {rep[rec][0]:.4f})")
    return warns


def _ci(t, nd=3) -> str:
    return f"{t[0]:.{nd}f} [{t[1]:.{nd}f}, {t[2]:.{nd}f}]"


def print_report(title: str, rep: dict) -> None:
    print("=" * 74 + f"\nEVALUATION -- {title}\n" + "=" * 74)
    print(f"n = {rep['n_samples']} tiles from {rep['n_groups']} slides/patients | CI: {rep['bootstrap']}")
    print("\n[1] PIXEL level (per tile)")
    print(f"  Dice {_ci(rep['dice'])} | IoU {_ci(rep['iou'])}")
    if "det_f1" in rep:
        print("\n[2] REGION level (IoU>=0.5, micro-averaged)")
        print(f"  Precision {_ci(rep['det_precision'])} | Recall {_ci(rep['det_recall'])} | F1 {_ci(rep['det_f1'])}")
    print("\n[3] TILE level: diseased (positive) vs non-diseased")
    print(f"  Accuracy {_ci(rep['accuracy'])} | Sensitivity {_ci(rep['sensitivity'])} | Specificity {_ci(rep['specificity'])}")
    print(f"  macro    P {rep['precision_macro'][0]:.3f} | R {rep['recall_macro'][0]:.3f} | F1 {rep['f1_macro'][0]:.3f}")
    print(f"  weighted P {rep['precision_weighted'][0]:.3f} | R {rep['recall_weighted'][0]:.3f} | F1 {rep['f1_weighted'][0]:.3f}")
    print(f"  ROC-AUC {rep['roc_auc']:.3f} {tuple(round(x, 3) for x in rep['roc_auc_ci'])} | PR-AUC(non-dis.) {rep['pr_auc_non_diseased']:.3f}")
    for name, d in rep["per_class"].items():
        print(f"  {name:13s} P {d['precision']:.3f} R {d['recall']:.3f} F1 {d['f1']:.3f} support {d['support']}")
    cm = rep["confusion_matrix"]
    print(f"  confusion [rows=true, cols=pred]: diseased {cm[0]} | non-diseased {cm[1]}")
    for w in rep["consistency_warnings"]:
        print("  !! CONSISTENCY WARNING:", w)
    print()


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=default)


def save_report(title: str, res: dict, out_dir: Path, tag: str, n_boot: int = N_BOOTSTRAP) -> dict:
    """compute + print + write report_<tag>.json and per_sample_<tag>.csv."""
    rep = compute_report(res, n_boot)
    print_report(title, rep)
    out_dir = Path(out_dir)
    save_json(rep, out_dir / f"report_{tag}.json")
    cols = {k: res[k] for k in RES_KEYS}
    n = len(res["y_true"])
    for k in ("groups", "det_tp", "det_fp", "det_fn"):
        if res.get(k) is not None and len(res[k]) == n:
            cols[k] = res[k]
    pd.DataFrame(cols).to_csv(out_dir / f"per_sample_{tag}.csv", index=False)
    return rep


# --------------------------------------------------------------------------- #
# ablation / significance (slide-level, not tile-level)
# --------------------------------------------------------------------------- #
def per_group_mean(values, groups) -> np.ndarray:
    """Mean of `values` inside each group, groups ordered by first appearance (aligned across arms)."""
    v = np.asarray(values, dtype=float)
    if groups is None or len(groups) != len(v):
        return v
    return pd.Series(v).groupby(pd.Series(list(groups)), sort=False).mean().to_numpy()


def safe_wilcoxon(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        return float("nan"), float("nan")
    if np.allclose(a, b):
        return 0.0, 1.0
    stat, p = stats.wilcoxon(a, b)
    return float(stat), float(p)


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def pairwise_significance_matrix(results: dict[str, list[float]], alpha: float = 0.05) -> pd.DataFrame:
    """All-pairs paired Wilcoxon + Cohen's d with Bonferroni correction (inputs: per-slide mean Dice)."""
    names = list(results)
    n_cmp = max(1, len(names) * (len(names) - 1) // 2)
    corrected = alpha / n_cmp
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            _, p = safe_wilcoxon(results[a], results[b])
            rows.append({"A": a, "B": b, "delta mean": float(np.mean(results[a]) - np.mean(results[b])),
                         "p-value": p, "Cohen's d": cohens_d(results[a], results[b]),
                         f"Significant (Bonferroni alpha={corrected:.4f})": bool(p < corrected)})
    return pd.DataFrame(rows)


def holm_adjust(pvals):
    """Holm-Bonferroni adjusted p-values (NaN-safe)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m); tmp[idx] = adj
    out[ok] = tmp
    return out


def ablation_summary(runs: list[dict], out_dir: Path, n_boot: int = N_BOOTSTRAP, name: str = "ablation") -> pd.DataFrame:
    """`runs`: [{'config': str, 'res': evaluation-result dict}, ...] -- all evaluated on the SAME test tiles.

    The arm called 'baseline' (else the first arm) is the reference. Tests are paired Wilcoxon on
    per-SLIDE/PATIENT mean Dice (tiles of one slide are not independent), Holm-adjusted over the arms.
    """
    ref_i = next((i for i, r in enumerate(runs) if r["config"] == "baseline"), 0)
    ref_res = runs[ref_i]["res"]
    ref_d = per_group_mean(ref_res["per_sample_dice"], ref_res.get("groups"))
    ref_mean_d, ref_mean_i = ref_d.mean(), per_group_mean(ref_res["per_sample_iou"], ref_res.get("groups")).mean()
    rows, pvals = [], []
    for i, run in enumerate(runs):
        rep = compute_report(run["res"], n_boot)
        d = per_group_mean(run["res"]["per_sample_dice"], run["res"].get("groups"))
        io = per_group_mean(run["res"]["per_sample_iou"], run["res"].get("groups"))
        p = np.nan if i == ref_i else safe_wilcoxon(ref_d, d)[1]
        pvals.append(p)
        rows.append({
            "Config": run["config"], "n_tiles": rep["n_samples"], "n_slides/patients": rep["n_groups"],
            "Dice [95% CI]": _ci(rep["dice"]), "IoU [95% CI]": _ci(rep["iou"]),
            "dDice vs baseline": "-" if i == ref_i else f"{d.mean() - ref_mean_d:+.4f}",
            "dIoU vs baseline": "-" if i == ref_i else f"{io.mean() - ref_mean_i:+.4f}",
            "Accuracy": f"{rep['accuracy'][0]:.3f}",
            "Precision (macro)": f"{rep['precision_macro'][0]:.3f}", "Recall (macro)": f"{rep['recall_macro'][0]:.3f}",
            "F1 (macro)": f"{rep['f1_macro'][0]:.3f}",
        })
    adj = holm_adjust(pvals)
    for row, p, pa in zip(rows, pvals, adj):
        row["p (Wilcoxon, per slide)"] = "-" if np.isnan(p) else f"{p:.4g}"
        row["p (Holm)"] = "-" if np.isnan(pa) else f"{pa:.4g}"
    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}_results.csv", index=False)
    best = max(range(len(runs)), key=lambda i: np.mean(runs[i]["res"]["per_sample_dice"]))
    print(f"\nBest arm by mean test Dice: '{runs[best]['config']}'. If a single-component arm beats 'both' "
          f"(or differences lie inside the CIs / p>0.05), say so and discuss it in the paper.")
    return df


def save_run_config(out_dir: Path, args, tag: str = "main", **extra) -> None:
    """Writes run_config_<tag>.json (all CLI args + split sizes) so every table can be traced to a run."""
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg.update(extra)
    save_json(cfg, Path(out_dir) / f"run_config_{tag}.json")


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def plot_history(history: dict, path: Path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loss_keys = [k for k in history if "loss" in k and history[k]]
    score_keys = [k for k in history if k.startswith("val_") and "loss" not in k and history[k]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k in loss_keys:
        axes[0].plot(range(1, len(history[k]) + 1), history[k], label=k)
    axes[0].set_xlabel("epoch"); axes[0].set_title("loss"); axes[0].legend()
    for k in score_keys:
        axes[1].plot(range(1, len(history[k]) + 1), history[k], label=k)
    axes[1].set_xlabel("epoch"); axes[1].set_title("validation scores"); axes[1].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)

