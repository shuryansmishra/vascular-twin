#!/usr/bin/env python3
"""Experiment E2: Domain-gap evaluation (SIMULATED vs real reference vs REAL PHANTOM scans)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phantom.acoustics import compute_cnr_db, simulate_bmode
from phantom.data_prep import pair_image_mask_files, read_grayscale_resized
from phantom.segmentation import eval_dice, make_unet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=None, help="Optional .pt model weights")
    ap.add_argument("--phantom-scans-dir", type=Path, default=Path("data/raw/phantom_scans"))
    ap.add_argument("--out-csv", type=Path, default=Path("reports/e2_domain_gap.csv"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_unet(pretrained=False, device=device)
    ckpt_status = "UNINITIALIZED_BASELINE_SMOKE"
    if args.checkpoint and args.checkpoint.exists():
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        ckpt_status = f"LOADED_{args.checkpoint.name}"

    rng = np.random.default_rng(11)
    sim_pairs = [simulate_bmode(rng, view="short") for _ in range(20)]
    x_sim = np.stack([a for a, _ in sim_pairs])
    y_sim = np.stack([b for _, b in sim_pairs])
    sim_cnr = float(np.nanmean([compute_cnr_db(a, b) for a, b in sim_pairs]))

    rows = [
        {
            "domain": "SIMULATED_digital_twin",
            "n_images": len(x_sim),
            "checkpoint": ckpt_status,
            "dice": round(eval_dice(model, x_sim, y_sim, device=device), 4),
            "mean_cnr_db": round(sim_cnr, 3),
        }
    ]

    if args.phantom_scans_dir.exists():
        pairs = pair_image_mask_files(args.phantom_scans_dir)
        if pairs:
            xp = np.stack([read_grayscale_resized(p_i, (256, 192), is_mask=False) for _, p_i, _ in pairs])
            yp = np.stack([read_grayscale_resized(p_m, (256, 192), is_mask=True) for _, _, p_m in pairs])
            ph_cnr = float(np.nanmean([compute_cnr_db(xp[i], yp[i]) for i in range(len(xp))]))
            rows.append(
                {
                    "domain": "REAL_PHANTOM_SCANS",
                    "n_images": len(xp),
                    "checkpoint": ckpt_status,
                    "dice": round(eval_dice(model, xp, yp, device=device), 4),
                    "mean_cnr_db": round(ph_cnr, 3),
                }
            )
    else:
        rows.append(
            {
                "domain": "REAL_PHANTOM_SCANS_LAB_DATA_NEEDED",
                "n_images": 0,
                "checkpoint": ckpt_status,
                "dice": None,
                "mean_cnr_db": None,
            }
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
