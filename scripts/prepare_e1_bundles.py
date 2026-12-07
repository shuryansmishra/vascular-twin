#!/usr/bin/env python3
"""Preprocess D1 SegThy, D2 Mendeley Carotid, and D3 Kaggle Nerve into compact .npz bundles for GPU runs.

Outputs under data/processed/ (gitignored):
- segthy_2d.npz (X, Y, groups)
- mendeley_carotid.npz (X, Y, groups)
- kaggle_nerve.npz (X, Y, groups)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from phantom.data_prep import (
    load_segthy_2d_slices,
    pair_image_mask_files,
    read_grayscale_resized,
)


def _save_uint8_npz(out_npz: Path, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    x_u8 = x if x.dtype == np.uint8 else np.clip(x * 255.0, 0.0, 255.0).round().astype(np.uint8)
    y_u8 = (y > 0.5).astype(np.uint8)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, X=x_u8, Y=y_u8, groups=groups)
    return {"path": str(out_npz), "n": len(x_u8), "subjects": len(set(groups.tolist())), "pos_frac": round(float(y_u8.mean()), 4)}


def build_mendeley_npz(in_dir: Path, out_npz: Path) -> dict:
    pairs = pair_image_mask_files(in_dir)
    if not pairs:
        raise FileNotFoundError(f"No Mendeley pairs in {in_dir}")
    x = np.stack([read_grayscale_resized(p_i, (256, 192), is_mask=False) for _, p_i, _ in pairs])
    y = np.stack([read_grayscale_resized(p_m, (256, 192), is_mask=True) for _, _, p_m in pairs])
    groups = np.array([f"mendeley_subj_{i // 100:02d}" for i in range(len(pairs))])
    return _save_uint8_npz(out_npz, x, y, groups)


def build_segthy_npz(in_dir: Path, out_npz: Path) -> dict:
    x, y, groups = load_segthy_2d_slices(in_dir, size_wh=(256, 192), max_slices_per_vol=30)
    return _save_uint8_npz(out_npz, x, y, groups)


def build_kaggle_nerve_npz(in_dir: Path, out_npz: Path, max_images: int = 3000, seed: int = 0) -> dict:
    train_dir = in_dir / "train"
    pairs = pair_image_mask_files(train_dir)
    if not pairs:
        raise FileNotFoundError(f"No Kaggle pairs in {train_dir}")
    rng = np.random.default_rng(seed)
    if len(pairs) > max_images:
        idx = sorted(rng.choice(len(pairs), size=max_images, replace=False).tolist())
        pairs = [pairs[i] for i in idx]
    x = np.stack([read_grayscale_resized(p_i, (256, 192), is_mask=False) for _, p_i, _ in pairs])
    y = np.stack([read_grayscale_resized(p_m, (256, 192), is_mask=True) for _, _, p_m in pairs])
    groups = np.array([f"kaggle_subj_{stem.split('_')[0]}" for stem, _, _ in pairs])
    return _save_uint8_npz(out_npz, x, y, groups)


def main() -> None:
    out_dir = Path("data/processed")
    summary = {}
    if Path("data/raw/mendeley_carotid").exists():
        summary["mendeley"] = build_mendeley_npz(Path("data/raw/mendeley_carotid"), out_dir / "mendeley_carotid.npz")
    if Path("data/raw/segthy/us_train.jsonl").exists():
        summary["segthy"] = build_segthy_npz(Path("data/raw/segthy"), out_dir / "segthy_2d.npz")
    if Path("data/raw/kaggle_nerve/train").exists():
        summary["kaggle_nerve"] = build_kaggle_nerve_npz(Path("data/raw/kaggle_nerve"), out_dir / "kaggle_nerve.npz")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
