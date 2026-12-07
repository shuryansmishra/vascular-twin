#!/usr/bin/env python3
"""Run Level-1 B-mode, speed-of-sound shift test, needle force trace, and Level-2 k-Wave CPU simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from phantom.acoustics import (
    check_speed_of_sound_shift,
    compute_cnr_db,
    simulate_bmode,
    simulate_kwave_level2,
    simulate_kwave_neck_pair,
)
from phantom.needle import simulate_force_trace


def run_level1_suite(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8))
    cnrs = []
    for col_idx in range(3):
        for row_idx, view in enumerate(("short", "long")):
            im, mask = simulate_bmode(rng, view=view)
            cnrs.append(compute_cnr_db(im, mask))
            ax = axes[row_idx, col_idx]
            ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            ax.contour(mask, levels=[0.5], colors="cyan", linewidths=0.8)
            ax.set_title(f"SIMULATED {view} #{col_idx + 1}")
            ax.axis("off")
    fig.suptitle("SIMULATED Level-1 Phantom B-Mode (cyan = ground-truth lumen)")
    fig.tight_layout()
    bmode_png = out_dir / "level1_bmode_SIMULATED.png"
    fig.savefig(bmode_png, dpi=150)
    plt.close(fig)

    sos_check = check_speed_of_sound_shift(seed=5)

    # Compare c=1540 vs c=1000 side-by-side visually
    spec = [{"diameter_mm": 6.0, "depth_to_top_mm": 9.0, "x_mm": 0.0, "slope": 0.0}]
    im_1540, m_1540 = simulate_bmode(np.random.default_rng(5), view="short", f=8.0, c=1540.0, vessels_spec=spec)
    im_1000, m_1000 = simulate_bmode(np.random.default_rng(5), view="short", f=8.0, c=1000.0, vessels_spec=spec)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.0))
    axes[0].imshow(im_1540, cmap="gray")
    axes[0].contour(m_1540, [0.5], colors="lime", linewidths=0.9)
    axes[0].set_title(f"SIMULATED c=1540 m/s (depth={sos_check['depth_1540_mm']:.1f} mm)")
    axes[1].imshow(im_1000, cmap="gray")
    axes[1].contour(m_1000, [0.5], colors="orange", linewidths=0.9)
    axes[1].set_title(f"SIMULATED c=1000 m/s (depth={sos_check['depth_1000_mm']:.1f} mm, {sos_check['ratio']:.2f}x)")
    fig.suptitle("SIMULATED Speed-of-Sound Depth Distortion Check")
    fig.tight_layout()
    sos_png = out_dir / "speed_of_sound_check_SIMULATED.png"
    fig.savefig(sos_png, dpi=150)
    plt.close(fig)

    # Needle force-depth SIMULATED demo
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    nrng = np.random.default_rng(7)
    for idx in range(5):
        tr = simulate_force_trace(nrng)
        ax.plot(tr["depth_mm"], tr["force_N"], alpha=0.85, label=f"SIMULATED trace #{idx + 1}")
    ax.set_xlabel("Insertion Depth (mm)")
    ax.set_ylabel("Axial Needle Force (N)")
    ax.set_title("SIMULATED Analytic Needle Force-Depth Traces (18G)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    needle_png = out_dir / "needle_force_traces_SIMULATED.png"
    fig.savefig(needle_png, dpi=150)
    plt.close(fig)

    return {
        "level1_bmode_png": str(bmode_png),
        "sos_check_png": str(sos_png),
        "needle_force_png": str(needle_png),
        "speed_of_sound_check": sos_check,
        "mean_cnr_db": round(float(np.nanmean(cnrs)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("reports/sim"))
    ap.add_argument("--skip-kwave", action="store_true")
    args = ap.parse_args()

    summary = run_level1_suite(args.out_dir)
    if not args.skip_kwave:
        kw_png = args.out_dir / "level2_kwave_SIMULATED.png"
        summary["level2_kwave"] = simulate_kwave_level2(out_png=kw_png)
        summary["level2_kwave"]["png"] = str(kw_png)

        kw_neck_png = args.out_dir / "level2_kwave_neck_SIMULATED.png"
        summary["level2_kwave_neck"] = simulate_kwave_neck_pair(out_png=kw_neck_png)
        summary["level2_kwave_neck"]["png"] = str(kw_neck_png)

    out_json = args.out_dir / "sim_summary_SIMULATED.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
