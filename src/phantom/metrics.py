"""Segmentation and statistical validation metrics (Dice, HD95 in mm, bootstrap CI)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice_score(pred: np.ndarray, target: np.ndarray) -> float:
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(target, dtype=bool)
    denom = int(p.sum()) + int(t.sum())
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, t).sum() / denom)


def hd95_mm(
    pred: np.ndarray,
    target: np.ndarray,
    spacing_mm: tuple[float, float] = (0.156, 0.156),
) -> float:
    """Compute symmetric 95th-percentile Hausdorff distance (mm) between 2D binary masks."""
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(target, dtype=bool)
    if not p.any() and not t.any():
        return 0.0
    if not p.any() or not t.any():
        h, w = p.shape
        return float(np.hypot(h * spacing_mm[0], w * spacing_mm[1]))

    p_surf = p ^ binary_erosion(p, iterations=1, border_value=0)
    t_surf = t ^ binary_erosion(t, iterations=1, border_value=0)

    dt_t = distance_transform_edt(~t_surf, sampling=spacing_mm)
    dt_p = distance_transform_edt(~p_surf, sampling=spacing_mm)

    d_pt = dt_t[p_surf]
    d_tp = dt_p[t_surf]
    all_d = np.concatenate([d_pt, d_tp])
    return float(np.percentile(all_d, 95))


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    if len(arr) == 1:
        v = float(arr[0])
        return {"mean": v, "std": 0.0, "ci_low": v, "ci_high": v}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means[b] = float(sample.mean())
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)), 4),
        "ci_low": round(float(np.percentile(means, 2.5)), 4),
        "ci_high": round(float(np.percentile(means, 97.5)), 4),
    }
