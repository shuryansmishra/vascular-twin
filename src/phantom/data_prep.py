"""Dataset loading, subject-wise splitting, SegThy 2D slicing, and RLE verification helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd

MASK_RE = re.compile(r"[_\-\s]?(mask|label|seg|segmentation|gt)$", re.IGNORECASE)
SEGTHY_VESSEL_LABELS = (2, 3, 4, 5)  # carotid_L, jugular_L, carotid_R, jugular_R


def decode_rle(rle_str: str, shape: tuple[int, int] = (420, 580)) -> np.ndarray:
    """Decode Kaggle ultrasound-nerve-segmentation column-major run-length encoding."""
    mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if not isinstance(rle_str, str) or not rle_str.strip():
        return mask.reshape(shape, order="F")
    nums = [int(x) for x in rle_str.strip().split()]
    for start, length in zip(nums[0::2], nums[1::2]):
        idx = start - 1
        mask[idx : idx + length] = 1
    return mask.reshape(shape, order="F")


def subject_wise_split(
    groups: list[str] | np.ndarray,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean (train_mask, test_mask) ensuring zero subject overlap."""
    g_arr = np.asarray(groups)
    unique_g = sorted(set(g_arr.tolist()))
    if len(unique_g) < 2:
        raise ValueError(f"Need at least 2 distinct subjects for subject-wise split, got {len(unique_g)}")
    rng = np.random.default_rng(seed)
    n_test = max(1, round(len(unique_g) * test_fraction))
    test_groups = set(rng.choice(unique_g, size=n_test, replace=False).tolist())
    test_mask = np.array([g in test_groups for g in g_arr], dtype=bool)
    return ~test_mask, test_mask


def pair_image_mask_files(root_dir: Path) -> list[tuple[str, Path, Path]]:
    """Pair image and mask files either by mask suffix or matching names in US/mask subfolders."""
    exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}
    files = sorted(p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)

    # Case 1: Subfolder-separated exact filenames (e.g. Mendeley "US images/" & "Expert mask images/")
    us_dir_files = {
        p.name: p
        for p in files
        if "mask" not in p.parent.name.lower() and "expert" not in p.parent.name.lower()
    }
    mask_dir_files = {p.name: p for p in files if "mask" in p.parent.name.lower()}
    if us_dir_files and mask_dir_files:
        shared = sorted(set(us_dir_files) & set(mask_dir_files))
        if shared:
            return [(Path(n).stem, us_dir_files[n], mask_dir_files[n]) for n in shared]

    # Case 2: Same-folder or suffix-based naming (e.g. Kaggle *_mask.tif)
    imgs = {p.stem.lower(): p for p in files if not MASK_RE.search(p.stem)}
    msks = {MASK_RE.sub("", p.stem.lower()): p for p in files if MASK_RE.search(p.stem)}
    keys = sorted(set(imgs) & set(msks))
    return [(k, imgs[k], msks[k]) for k in keys]


def read_grayscale_resized(path: Path, size_wh: tuple[int, int] = (256, 192), is_mask: bool = False) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY)
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    im_r = cv2.resize(im.astype(np.float32), size_wh, interpolation=interp)
    if is_mask:
        return (im_r > 0).astype(np.uint8)
    lo, hi = float(im_r.min()), float(im_r.max())
    return ((im_r - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def load_segthy_2d_slices(
    segthy_dir: Path,
    size_wh: tuple[int, int] = (256, 192),
    max_slices_per_vol: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load transverse 2D vessel slices from SegThy `us` volumes with subject-ID grouping."""
    jsonl = segthy_dir / "us_train.jsonl"
    if not jsonl.exists():
        raise FileNotFoundError(f"Missing {jsonl}")

    imgs_out: list[np.ndarray] = []
    msks_out: list[np.ndarray] = []
    groups_out: list[str] = []

    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        meta = json.loads(line)
        if meta.get("annotation_gap"):
            continue
        img_rel = meta.get("image") or meta.get("image_path")
        msk_rel = meta.get("mask") or meta.get("label") or meta.get("mask_path")
        if not img_rel or not msk_rel:
            continue
        if "network_results" in str(img_rel) or "network_results" in str(msk_rel):
            continue
        img_path = segthy_dir / img_rel
        msk_path = segthy_dir / msk_rel
        if not img_path.exists() or not msk_path.exists():
            continue

        subj = str(meta.get("subject_id", img_path.stem.split("_")[0]))
        nii_im = nib.load(str(img_path))
        nii_mk = nib.load(str(msk_path))
        vol = np.asarray(nii_im.dataobj, dtype=np.float32)
        msk = np.asarray(nii_mk.dataobj)
        if vol.ndim == 4:
            vol = vol[..., 0]
        if msk.ndim == 4:
            msk = msk[..., 0]

        axcodes = nib.aff2axcodes(nii_mk.affine)
        slice_axis = next((i for i, c in enumerate(axcodes) if c in ("S", "I")), 2)
        in_plane = [a for a in (0, 1, 2) if a != slice_axis]
        ap_axis = next((a for a in in_plane if axcodes[a] in ("A", "P")), in_plane[0])
        lr_axis = next(a for a in in_plane if a != ap_axis)

        # Orient probe/skin edge to row 0 (detect bright probe interface on SegThy US)
        s0, s1 = vol.shape[lr_axis] // 3, max(vol.shape[lr_axis] // 3 + 1, 2 * vol.shape[lr_axis] // 3)
        z0, z1 = vol.shape[slice_axis] // 3, max(vol.shape[slice_axis] // 3 + 1, 2 * vol.shape[slice_axis] // 3)
        slc = [slice(None), slice(None), slice(None)]
        slc[lr_axis] = slice(s0, s1)
        slc[slice_axis] = slice(z0, z1)
        prof = vol[tuple(slc)].mean(axis=tuple(i for i in range(3) if i != ap_axis))
        nz = np.where(prof > 1.0)[0]
        flip_ap = axcodes[ap_axis] == "A"
        if len(nz) >= 12:
            a, b = int(nz[0]), int(nz[-1])
            span = max(4, (b - a) // 4)
            if float(prof[b - span + 1 : b + 1].mean()) > float(prof[a : a + span].mean()):
                flip_ap = True

        # Collect slices that actually contain at least one vessel label (2..5)
        vessel_present = ((msk == 2) | (msk == 3) | (msk == 4) | (msk == 5)).any(
            axis=tuple(a for a in (0, 1, 2) if a != slice_axis)
        )
        vessel_indices = np.where(vessel_present)[0].tolist()
        if not vessel_indices:
            continue
        if len(vessel_indices) > max_slices_per_vol:
            step = np.linspace(0, len(vessel_indices) - 1, max_slices_per_vol, dtype=int)
            vessel_indices = [vessel_indices[i] for i in step]

        rem_axes = [a for a in (0, 1, 2) if a != slice_axis]
        for s_idx in vessel_indices:
            s_tuple = [slice(None), slice(None), slice(None)]
            s_tuple[slice_axis] = int(s_idx)
            sl_i = vol[tuple(s_tuple)]
            sl_m = msk[tuple(s_tuple)]
            if rem_axes[0] != ap_axis:
                sl_i = sl_i.T
                sl_m = sl_m.T
            if flip_ap:
                sl_i = sl_i[::-1, :]
                sl_m = sl_m[::-1, :]
            bin_m = np.isin(sl_m, SEGTHY_VESSEL_LABELS).astype(np.uint8)
            lo, hi = float(sl_i.min()), float(sl_i.max())
            sl_norm = ((sl_i - lo) / max(hi - lo, 1e-6)).astype(np.float32)
            imgs_out.append(cv2.resize(sl_norm, size_wh, interpolation=cv2.INTER_AREA))
            msks_out.append((cv2.resize(bin_m, size_wh, interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8))
            groups_out.append(subj)

    if not imgs_out:
        raise ValueError(f"No valid annotated vessel slices extracted from {segthy_dir}")
    return np.stack(imgs_out), np.stack(msks_out), np.array(groups_out)


def verify_kaggle_rle_consistency(kaggle_dir: Path, n_samples: int = 20) -> dict:
    """Verify Kaggle train_masks.csv non-empty RLE masks match train/*_mask.tif on n_samples."""
    csv_path = kaggle_dir / "train_masks.csv"
    train_dir = kaggle_dir / "train"
    if not csv_path.exists() or not train_dir.exists():
        raise FileNotFoundError(f"Expected train_masks.csv and train/ under {kaggle_dir}")
    df = pd.read_csv(csv_path)
    non_empty = df[df["pixels"].notna()]
    sample = (non_empty if len(non_empty) >= n_samples else df).head(n_samples)
    checked = 0
    mismatches = 0
    for _, row in sample.iterrows():
        subj, img_id = str(row["subject"]), str(row["img"])
        tif_path = train_dir / f"{subj}_{img_id}_mask.tif"
        if not tif_path.exists():
            continue
        tif = (cv2.imread(str(tif_path), cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)
        rle_val = "" if pd.isna(row["pixels"]) else str(row["pixels"])
        rle_mask = decode_rle(rle_val, shape=tif.shape)
        checked += 1
        if not np.array_equal(tif, rle_mask):
            mismatches += 1
    return {"checked": checked, "mismatches": mismatches, "pass": checked > 0 and mismatches == 0}
