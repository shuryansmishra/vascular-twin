#!/usr/bin/env python3
"""Verify locally downloaded datasets (D1 SegThy, D2 Mendeley Carotid, D3 Kaggle Nerve)."""

from __future__ import annotations

import json
from pathlib import Path

from phantom.data_prep import (
    load_segthy_2d_slices,
    pair_image_mask_files,
    verify_kaggle_rle_consistency,
)


def main() -> None:
    report: dict[str, object] = {}

    segthy_dir = Path("data/raw/segthy")
    if (segthy_dir / "us_train.jsonl").exists():
        x, y, g = load_segthy_2d_slices(segthy_dir, max_slices_per_vol=10)
        report["segthy_D1"] = {
            "status": "VERIFIED",
            "slices_sampled": len(x),
            "subjects": len(set(g.tolist())),
            "pos_fraction": round(float(y.mean()), 4),
        }
    else:
        report["segthy_D1"] = {"status": "NOT_DOWNLOADED"}

    mendeley_dir = Path("data/raw/mendeley_carotid")
    if mendeley_dir.exists() and any(mendeley_dir.rglob("*.png")):
        pairs = pair_image_mask_files(mendeley_dir)
        report["mendeley_D2"] = {"status": "VERIFIED" if pairs else "UNPAIRED", "pairs": len(pairs)}
    else:
        report["mendeley_D2"] = {"status": "NOT_DOWNLOADED"}

    kaggle_dir = Path("data/raw/kaggle_nerve")
    if (kaggle_dir / "train_masks.csv").exists() and (kaggle_dir / "train").exists():
        report["kaggle_nerve_D3"] = verify_kaggle_rle_consistency(kaggle_dir, n_samples=20)
    else:
        report["kaggle_nerve_D3"] = {"status": "NOT_DOWNLOADED"}

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
