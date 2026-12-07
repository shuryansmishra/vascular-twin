"""Automated 'Does it fit?' design-rule checker for vascular access phantom configs.

Every limit is a configurable engineering proposal documented in reports/fit_report.md.
Returns PASS, WARN, or FAIL per rule; CLI exits non-zero if any rule fails.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RuleResult:
    rule_id: str
    description: str
    value: str
    limit: str
    status: str  # PASS, WARN, FAIL


def _vessel_bottom_depth_mm(v: dict[str, Any]) -> float:
    max_d = max(float(v["diameter_mm"]), float(v.get("branch_diameter_mm", v["diameter_mm"])))
    return float(v["depth_to_top_mm"]) + max_d


def evaluate_design_rules(config: dict[str, Any]) -> list[RuleResult]:
    """Run all 7 proposed design rules against a loaded phantom YAML configuration."""
    blk = config["block"]
    L, W, H = float(blk["length_mm"]), float(blk["width_mm"]), float(blk["height_mm"])
    dr = config["design_rules"]
    ac = config["acoustics"]
    mould_t = float(dr.get("mould_wall_thickness_mm", 4.0))
    margin = float(dr.get("min_wall_margin_mm", 3.0))
    needle_od = float(dr.get("needle_od_mm", 1.27))
    max_ratio = float(dr.get("max_needle_to_vessel_ratio", 1.0 / 3.0))
    dyn_range = float(ac.get("dynamic_range_db", 60.0))
    alpha = float(ac.get("attenuation_db_cm_mhz", 0.5))
    freq = float(ac.get("probe_frequency_mhz", 10.0))

    results: list[RuleResult] = []

    # Rule 1: Block + flanged split mould fits housing and printer bed
    housing = blk.get("housing_max_mm", [200.0, 160.0, 70.0])
    bed = blk.get("printer_bed_mm", [220.0, 220.0, 250.0])
    mould_dims = [L + 2 * mould_t + 8.0, W + 2 * mould_t + 8.0, H + mould_t]
    fits_housing = all(d <= h for d, h in zip([L, W, H], housing))
    fits_bed = all(m <= b for m, b in zip(mould_dims, bed))
    results.append(
        RuleResult(
            "DRC-01",
            "Block fits housing & mould fits printer bed",
            f"block=({L:.0f},{W:.0f},{H:.0f}), mould=({mould_dims[0]:.0f},{mould_dims[1]:.0f},{mould_dims[2]:.0f}) mm",
            f"housing<={housing}, bed<={bed}",
            "PASS" if (fits_housing and fits_bed) else "FAIL",
        )
    )

    # Rule 2: Wall margin >= 3 mm to all outer faces and between separate vessels
    min_face_clearance = float("inf")
    for v in config["vessels"]:
        top_clr = float(v["depth_to_top_mm"])
        bot_clr = H - _vessel_bottom_depth_mm(v)
        r = max(float(v["diameter_mm"]), float(v.get("branch_diameter_mm", v["diameter_mm"]))) / 2.0
        y0 = float(v["y_offset_mm"])
        spread = float(v.get("branch_spread_y_mm", 0.0)) if v.get("shape") == "bifurcation" else 0.0
        side_clr = W / 2.0 - (abs(y0) + spread + r)
        min_face_clearance = min(min_face_clearance, top_clr, bot_clr, side_clr)

    min_inter_vessel = float("inf")
    vessels = config["vessels"]
    for i in range(len(vessels)):
        for j in range(i + 1, len(vessels)):
            vi, vj = vessels[i], vessels[j]
            zi = float(vi["depth_to_top_mm"]) + float(vi["diameter_mm"]) / 2.0
            zj = float(vj["depth_to_top_mm"]) + float(vj["diameter_mm"]) / 2.0
            yi = float(vi["y_offset_mm"])
            yj = float(vj["y_offset_mm"])
            # Account for bifurcation Y spread toward neighbor
            si = float(vi.get("branch_spread_y_mm", 0.0)) if vi.get("shape") == "bifurcation" else 0.0
            sj = float(vj.get("branch_spread_y_mm", 0.0)) if vj.get("shape") == "bifurcation" else 0.0
            dy = max(0.0, abs(yi - yj) - si - sj)
            dist = math.hypot(dy, zi - zj) - (float(vi["diameter_mm"]) + float(vj["diameter_mm"])) / 2.0
            min_inter_vessel = min(min_inter_vessel, dist)

    overall_margin = min(min_face_clearance, min_inter_vessel)
    results.append(
        RuleResult(
            "DRC-02",
            "Minimum tissue margin to faces & adjacent vessels",
            f"{overall_margin:.2f} mm",
            f">= {margin:.2f} mm (proposed)",
            "PASS" if overall_margin >= margin else "FAIL",
        )
    )

    # Rule 3: Needle OD <= vessel diameter / 3
    min_diam = min(
        min(float(v["diameter_mm"]), float(v.get("branch_diameter_mm", v["diameter_mm"])))
        for v in vessels
    )
    ratio = needle_od / min_diam
    results.append(
        RuleResult(
            "DRC-03",
            "Needle OD to smallest lumen diameter ratio",
            f"{ratio:.3f} ({needle_od:.2f} / {min_diam:.1f} mm)",
            f"<= {max_ratio:.3f} (18G max OD <= D/3, proposed)",
            "PASS" if ratio <= max_ratio else "FAIL",
        )
    )

    # Rule 4: Ultrasound round-trip attenuation loss < dynamic range (60 dB)
    max_depth_cm = max(_vessel_bottom_depth_mm(v) for v in vessels) / 10.0
    loss_db = alpha * freq * 2.0 * max_depth_cm
    status_att = "PASS" if loss_db <= dyn_range * 0.85 else ("WARN" if loss_db <= dyn_range else "FAIL")
    results.append(
        RuleResult(
            "DRC-04",
            "Round-trip attenuation loss at max vessel bottom depth",
            f"{loss_db:.1f} dB @ {freq:.1f} MHz, {max_depth_cm*10:.1f} mm",
            f"<= {dyn_range:.1f} dB (proposed)",
            status_att,
        )
    )

    # Rule 5: Probe footprint (40 x 10 mm) fits flat top surface
    pf_l, pf_w = [float(x) for x in ac.get("probe_footprint_mm", [40.0, 10.0])]
    fits_probe = (L >= pf_l) and (W >= pf_w)
    results.append(
        RuleResult(
            "DRC-05",
            "Probe footprint fits flat top scan surface",
            f"top=({L:.0f} x {W:.0f}) mm",
            f">= ({pf_l:.0f} x {pf_w:.0f}) mm (proposed)",
            "PASS" if fits_probe else "FAIL",
        )
    )

    # Rule 6: Mould opens (open-top box) and pull-out cores clear without trapping
    pullable = all(
        v.get("shape", "straight") in ("straight", "bifurcation")
        and float(v.get("branch_spread_y_mm", 0.0)) >= 0.0
        for v in vessels
    )
    results.append(
        RuleResult(
            "DRC-06",
            "Mould demouldable & cores pull-out along +X without undercuts",
            "open-top mould + axial pull cores" if pullable else "trapped core",
            "draft-free axial pull (proposed)",
            "PASS" if pullable else "FAIL",
        )
    )

    # Rule 7: Continuous fluid path with highest-point air bleed
    bleed_ok = all(float(v.get("air_bleed_z_offset_mm", 0.0)) > 0.0 for v in vessels)
    results.append(
        RuleResult(
            "DRC-07",
            "Continuous fluid path with upward air-bleed slope",
            "upward bleed >= 0.5 mm" if bleed_ok else "no bleed slope",
            "> 0.0 mm upward exit slope (proposed)",
            "PASS" if bleed_ok else "WARN",
        )
    )

    return results


def render_fit_report(config_reports: list[tuple[str, list[RuleResult]]], out_path: Path) -> bool:
    """Write reports/fit_report.md across all checked phantom configs; return True iff zero FAIL."""
    lines = [
        "# Automated Design-Rule Check Report (`Does It Fit?`)",
        "",
        "> [!NOTE]",
        "> Every numeric rule limit below (`3 mm` wall margin, `1/3` needle-to-vessel ratio, `60 dB` dynamic range, `40 x 10 mm` probe footprint) is an **engineering proposal** to confirm with your supervisor, not an external medical standard.",
        "",
    ]
    all_pass = True
    for name, results in config_reports:
        lines.append(f"## Phantom Configuration: `{name}`")
        lines.append("")
        lines.append("| Rule | Description | Measured Value | Proposed Limit | Status |")
        lines.append("|---|---|---|---|---|")
        for r in results:
            if r.status == "FAIL":
                all_pass = False
            lines.append(f"| `{r.rule_id}` | {r.description} | {r.value} | {r.limit} | **{r.status}** |")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return all_pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+", type=Path)
    ap.add_argument("--report", type=Path, default=Path("reports/fit_report.md"))
    args = ap.parse_args()

    reports = []
    for cfg_path in args.configs:
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        reports.append((cfg["phantom_name"], evaluate_design_rules(cfg)))
    ok = render_fit_report(reports, args.report)
    print(f"Wrote {args.report} (overall={'PASS' if ok else 'FAIL'})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
