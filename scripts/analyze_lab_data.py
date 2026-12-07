#!/usr/bin/env python3
"""Analyze lab_data/*.csv templates cleanly (runs on empty templates without inventing numbers)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def summarize_numeric(df: pd.DataFrame, group_col: str | None, value_cols: list[str]) -> list[dict]:
    if df.empty:
        return []
    rows = []
    if group_col and group_col in df.columns:
        groups = df.groupby(group_col, dropna=False)
    else:
        groups = [("ALL", df)]
    for key, sub in groups:
        entry: dict[str, object] = {group_col or "group": key, "n_rows": len(sub)}
        for col in value_cols:
            if col not in sub.columns:
                continue
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            entry[f"{col}_n"] = len(vals)
            entry[f"{col}_mean"] = round(float(vals.mean()), 4) if len(vals) else None
            entry[f"{col}_sd"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else None
        rows.append(entry)
    return rows


def load_cad_targets(config_paths: list[Path]) -> dict[str, dict[str, float]]:
    targets: dict[str, dict[str, float]] = {}
    for cp in config_paths:
        if not cp.exists():
            continue
        cfg = yaml.safe_load(cp.read_text(encoding="utf-8"))
        for v in cfg.get("vessels", []):
            targets[v["id"]] = {
                "cad_diameter_mm": float(v["diameter_mm"]),
                "cad_depth_to_top_mm": float(v["depth_to_top_mm"]),
            }
    return targets


def analyze_lab_directory(lab_dir: Path, configs_dir: Path, out_md: Path) -> dict:
    acoustic = pd.read_csv(lab_dir / "acoustic_coupons.csv")
    mechanical = pd.read_csv(lab_dir / "mechanical_coupons.csv")
    needle = pd.read_csv(lab_dir / "needle_force_traces.csv")
    durability = pd.read_csv(lab_dir / "durability_log.csv")
    imaging = pd.read_csv(lab_dir / "imaging_validation.csv")

    cad_targets = load_cad_targets([configs_dir / "design_peripheral.yaml", configs_dir / "design_neck.yaml"])

    ac_sum = summarize_numeric(acoustic, "recipe_id", ["speed_m_s", "attenuation_db_cm_mhz"])
    mech_sum = summarize_numeric(mechanical, "recipe_id", ["modulus_kpa"])
    needle_sum = summarize_numeric(needle, "needle_gauge", ["force_N", "depth_mm"])
    dur_sum = summarize_numeric(durability, "phantom_id", ["puncture_count", "weight_g"])

    img_cmp = []
    if not imaging.empty:
        for vid, sub in imaging.groupby("vessel_id"):
            d_vals = pd.to_numeric(sub["measured_diameter_mm"], errors="coerce").dropna()
            z_vals = pd.to_numeric(sub["measured_depth_mm"], errors="coerce").dropna()
            c_vals = pd.to_numeric(sub["cnr"], errors="coerce").dropna()
            tgt = cad_targets.get(str(vid), {})
            d_mean = float(d_vals.mean()) if len(d_vals) else None
            z_mean = float(z_vals.mean()) if len(z_vals) else None
            img_cmp.append(
                {
                    "vessel_id": vid,
                    "n": len(sub),
                    "measured_diameter_mean_mm": round(d_mean, 3) if d_mean is not None else None,
                    "cad_diameter_mm": tgt.get("cad_diameter_mm"),
                    "diameter_abs_err_mm": (
                        round(abs(d_mean - tgt["cad_diameter_mm"]), 3)
                        if (d_mean is not None and "cad_diameter_mm" in tgt)
                        else None
                    ),
                    "measured_depth_mean_mm": round(z_mean, 3) if z_mean is not None else None,
                    "cad_depth_to_top_mm": tgt.get("cad_depth_to_top_mm"),
                    "depth_abs_err_mm": (
                        round(abs(z_mean - tgt["cad_depth_to_top_mm"]), 3)
                        if (z_mean is not None and "cad_depth_to_top_mm" in tgt)
                        else None
                    ),
                    "cnr_mean": round(float(c_vals.mean()), 3) if len(c_vals) else None,
                }
            )

    summary = {
        "acoustic": ac_sum,
        "mechanical": mech_sum,
        "needle_force": needle_sum,
        "durability": dur_sum,
        "imaging_vs_cad": img_cmp,
    }

    lines = [
        "# Lab Characterization Summary (`REAL` Measurements)",
        "",
        "> [!IMPORTANT]",
        "> Zero numbers are invented when templates are empty. Unpopulated sections explicitly report **LAB DATA NEEDED**.",
        "",
    ]
    for title, rows in (
        ("Acoustic Coupons", ac_sum),
        ("Mechanical Coupons", mech_sum),
        ("Needle Puncture Force", needle_sum),
        ("Durability Log", dur_sum),
        ("Imaging Validation vs CAD/Simulator", img_cmp),
    ):
        lines.append(f"## {title}")
        if not rows:
            lines.append("- Status: **LAB DATA NEEDED** (`n = 0` rows recorded).")
        else:
            df_r = pd.DataFrame(rows)
            lines.append(df_r.to_markdown(index=False))
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab-dir", type=Path, default=Path("lab_data"))
    ap.add_argument("--configs-dir", type=Path, default=Path("configs"))
    ap.add_argument("--out-md", type=Path, default=Path("reports/lab_summary.md"))
    args = ap.parse_args()
    summary = analyze_lab_directory(args.lab_dir, args.configs_dir, args.out_md)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
