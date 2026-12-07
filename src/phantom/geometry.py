"""Parametric CadQuery CAD generator for vascular access phantoms, split moulds, cores, and landmarks.

Coordinate convention (mm):
- X: length along vessel axis (-L/2 .. +L/2)
- Y: width across phantom (-W/2 .. +W/2)
- Z: vertical axis; top scan surface at Z = 0, bottom of block at Z = -H
  VATA specs measure depth to the TOP of the vessel, so:
    centerline_depth_mm = depth_to_top_mm + diameter_mm / 2
    centerline_z_mm = -centerline_depth_mm
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cadquery as cq
import trimesh
import yaml


def load_design_config(config_path: Path) -> dict[str, Any]:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def vessel_centerline_depth_mm(vessel: dict[str, Any]) -> float:
    return float(vessel["depth_to_top_mm"]) + float(vessel["diameter_mm"]) / 2.0


def _build_straight_core(
    length_mm: float,
    diameter_mm: float,
    y_offset_mm: float,
    center_z_mm: float,
    air_bleed_z_offset_mm: float,
    clearance_mm: float,
) -> cq.Workplane:
    """Build a straight cylindrical pull-out core with slight upward bleed slope and pull handle."""
    total_len = length_mm + 2.0 * clearance_mm
    r = diameter_mm / 2.0
    p0 = (-total_len / 2.0, y_offset_mm, center_z_mm)
    p1 = (total_len / 2.0, y_offset_mm, center_z_mm + air_bleed_z_offset_mm)
    dx = p1[0] - p0[0]
    dz = p1[2] - p0[2]
    axis_len = math.hypot(dx, dz)
    slope_deg = math.degrees(math.atan2(dz, dx))

    core = (
        cq.Workplane("YZ")
        .circle(r)
        .extrude(axis_len)
        .translate((-axis_len / 2.0, y_offset_mm, center_z_mm + air_bleed_z_offset_mm / 2.0))
        .rotate((0, y_offset_mm, center_z_mm), (0, y_offset_mm + 1, center_z_mm), -slope_deg)
    )
    handle = (
        cq.Workplane("YZ")
        .rect(diameter_mm * 1.4, diameter_mm * 1.4)
        .extrude(6.0)
        .translate((total_len / 2.0, y_offset_mm, center_z_mm + air_bleed_z_offset_mm))
    )
    return core.union(handle)


def _build_bifurcated_core(
    length_mm: float,
    trunk_diameter_mm: float,
    branch_diameter_mm: float,
    y_offset_mm: float,
    center_z_mm: float,
    bifurcation_x_mm: float,
    branch_spread_y_mm: float,
    air_bleed_z_offset_mm: float,
    clearance_mm: float,
) -> cq.Workplane:
    """Build a Y-shaped bifurcating vessel core whose two branches exit +X smoothly."""
    x_start = -length_mm / 2.0 - clearance_mm
    x_end = length_mm / 2.0 + clearance_mm
    r_trunk = trunk_diameter_mm / 2.0
    r_branch = branch_diameter_mm / 2.0

    trunk_path = (
        cq.Workplane("XZ")
        .moveTo(x_start, center_z_mm)
        .lineTo(bifurcation_x_mm, center_z_mm + air_bleed_z_offset_mm * 0.4)
    )
    trunk = (
        cq.Workplane("YZ")
        .workplane(offset=x_start)
        .center(y_offset_mm, center_z_mm)
        .circle(r_trunk)
        .sweep(trunk_path)
    )

    solids = [trunk]
    for sign in (-1.0, 1.0):
        y_exit = y_offset_mm + sign * branch_spread_y_mm
        z_mid = center_z_mm + air_bleed_z_offset_mm * 0.7
        z_exit = center_z_mm + air_bleed_z_offset_mm
        pts = [
            (bifurcation_x_mm, y_offset_mm, center_z_mm + air_bleed_z_offset_mm * 0.4),
            (
                bifurcation_x_mm + (x_end - bifurcation_x_mm) * 0.35,
                y_offset_mm + sign * branch_spread_y_mm * 0.65,
                z_mid,
            ),
            (x_end, y_exit, z_exit),
        ]
        wire = cq.Workplane("XY").spline(pts)
        branch = (
            cq.Workplane("YZ")
            .workplane(offset=bifurcation_x_mm)
            .center(y_offset_mm, center_z_mm + air_bleed_z_offset_mm * 0.4)
            .circle(r_branch)
            .sweep(wire, isFrenet=True)
        )
        solids.append(branch)

    combined = solids[0]
    for s in solids[1:]:
        combined = combined.union(s)
    return combined


def _build_split_mould_with_pins(
    length_mm: float,
    width_mm: float,
    height_mm: float,
    mould_t: float,
    cores: list[cq.Workplane],
) -> tuple[cq.Workplane, cq.Workplane]:
    """Create lower & upper split mould halves with 4 alignment pins/sockets for demoulding."""
    outer_l = length_mm + 2 * mould_t + 8.0
    outer_w = width_mm + 2 * mould_t + 8.0
    z_split = -height_mm / 2.0

    # Full mould shell around block cavity
    outer_box = (
        cq.Workplane("XY")
        .box(outer_l, outer_w, height_mm + mould_t, centered=(True, True, False))
        .translate((0, 0, -(height_mm + mould_t)))
    )
    cavity = (
        cq.Workplane("XY")
        .box(length_mm, width_mm, height_mm + 1.0, centered=(True, True, False))
        .translate((0, 0, -height_mm))
    )
    shell = outer_box.cut(cavity)
    for core in cores:
        shell = shell.cut(core)

    # Cut shell into lower half (Z <= z_split) and upper half (Z > z_split)
    upper_cutter = (
        cq.Workplane("XY")
        .box(outer_l + 4.0, outer_w + 4.0, height_mm + 10.0, centered=(True, True, False))
        .translate((0, 0, z_split))
    )
    lower_cutter = (
        cq.Workplane("XY")
        .box(outer_l + 4.0, outer_w + 4.0, height_mm + 10.0, centered=(True, True, False))
        .translate((0, 0, z_split - (height_mm + 10.0)))
    )
    mould_lower = shell.cut(upper_cutter)
    mould_upper = shell.cut(lower_cutter)

    # 4 corner alignment pins protruding upward from lower half & matching sockets in upper half
    pin_x = length_mm / 2.0 + mould_t + 1.5
    pin_y = width_mm / 2.0 + mould_t + 1.5
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            pin = (
                cq.Workplane("XY")
                .center(sx * pin_x, sy * pin_y)
                .circle(2.2)
                .extrude(5.0)
                .translate((0, 0, z_split))
            )
            socket = (
                cq.Workplane("XY")
                .center(sx * pin_x, sy * pin_y)
                .circle(2.45)
                .extrude(5.4)
                .translate((0, 0, z_split))
            )
            mould_lower = mould_lower.union(pin)
            mould_upper = mould_upper.cut(socket)

    return mould_lower, mould_upper


def _build_neck_landmarks(config: dict[str, Any]) -> cq.Workplane | None:
    """Build rigid trachea cylinder + clavicle bar landmark proxies for Stage 2 neck phantoms."""
    lm = config.get("landmarks")
    if not lm:
        return None
    blk = config["block"]
    L = float(blk["length_mm"])
    W = float(blk["width_mm"])
    H = float(blk["height_mm"])

    trachea_y = min(float(lm.get("trachea_approx_y_mm", 24.0)), W / 2.0 - 12.0)
    trachea = (
        cq.Workplane("YZ")
        .circle(8.0)
        .extrude(L * 0.75)
        .translate((-L * 0.375, trachea_y, -min(H - 12.0, 22.0)))
    )
    clavicle_x = min(float(lm.get("clavicle_end_x_mm", 62.0)), L / 2.0 - 10.0)
    clavicle = (
        cq.Workplane("XZ")
        .circle(5.5)
        .extrude(W * 0.7)
        .translate((clavicle_x, -W * 0.35, -14.0))
    )
    return trachea.union(clavicle)


def build_phantom_cad(config: dict[str, Any]) -> dict[str, Any]:
    """Build CadQuery solids for tissue block (with vessel lumens), cores, split mould, and landmarks."""
    blk = config["block"]
    L = float(blk["length_mm"])
    W = float(blk["width_mm"])
    H = float(blk["height_mm"])
    mould_t = float(config["design_rules"].get("mould_wall_thickness_mm", 4.0))
    clearance = float(config["design_rules"].get("core_pull_clearance_mm", 15.0))

    raw_block = cq.Workplane("XY").box(L, W, H, centered=(True, True, False)).translate((0, 0, -H))

    cores: list[cq.Workplane] = []
    vessel_summary: list[dict[str, Any]] = []

    for v in config["vessels"]:
        cz = -vessel_centerline_depth_mm(v)
        bleed = float(v.get("air_bleed_z_offset_mm", 0.5))
        if v.get("shape", "straight") == "bifurcation":
            core = _build_bifurcated_core(
                length_mm=L,
                trunk_diameter_mm=float(v["diameter_mm"]),
                branch_diameter_mm=float(v.get("branch_diameter_mm", v["diameter_mm"])),
                y_offset_mm=float(v["y_offset_mm"]),
                center_z_mm=cz,
                bifurcation_x_mm=float(v.get("bifurcation_x_mm", 0.0)),
                branch_spread_y_mm=float(v.get("branch_spread_y_mm", 12.0)),
                air_bleed_z_offset_mm=bleed,
                clearance_mm=clearance,
            )
        else:
            core = _build_straight_core(
                length_mm=L,
                diameter_mm=float(v["diameter_mm"]),
                y_offset_mm=float(v["y_offset_mm"]),
                center_z_mm=cz,
                air_bleed_z_offset_mm=bleed,
                clearance_mm=clearance,
            )
        cores.append(core)
        vessel_summary.append(
            {
                "id": v["id"],
                "shape": v.get("shape", "straight"),
                "diameter_mm": float(v["diameter_mm"]),
                "depth_to_top_mm": float(v["depth_to_top_mm"]),
                "centerline_depth_mm": -cz,
                "y_offset_mm": float(v["y_offset_mm"]),
            }
        )

    tissue_with_lumens = raw_block
    for core in cores:
        tissue_with_lumens = tissue_with_lumens.cut(core)

    mould_lower, mould_upper = _build_split_mould_with_pins(L, W, H, mould_t, cores)

    cores_union = cores[0]
    for c in cores[1:]:
        cores_union = cores_union.union(c)

    out: dict[str, Any] = {
        "tissue_block": tissue_with_lumens,
        "mould_lower": mould_lower,
        "mould_upper": mould_upper,
        "cores": cores_union,
        "summary": {
            "phantom_name": config["phantom_name"],
            "block_mm": {"length": L, "width": W, "height": H},
            "vessels": vessel_summary,
        },
    }
    landmarks = _build_neck_landmarks(config)
    if landmarks is not None:
        out["landmarks"] = landmarks
    return out


def _cq_volume_mm3(wp: cq.Workplane) -> float:
    return float(sum(s.Volume() for s in wp.vals()))


def export_phantom_stls(config_path: Path, out_dir: Path) -> dict[str, Any]:
    """Generate CAD parts, export STL files, and verify watertightness and volume via trimesh."""
    config = load_design_config(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = build_phantom_cad(config)
    name = config["phantom_name"]

    mesh_checks: dict[str, Any] = {}
    export_keys = [k for k in ("tissue_block", "mould_lower", "mould_upper", "cores", "landmarks") if k in parts]
    for key in export_keys:
        stl_path = out_dir / f"{name}_{key}.stl"
        cq.exporters.export(parts[key], str(stl_path))
        tm = trimesh.load_mesh(str(stl_path))
        cq_vol = _cq_volume_mm3(parts[key])
        tm_vol = float(abs(tm.volume)) if tm.is_volume else float(tm.volume)
        rel_err = abs(tm_vol - cq_vol) / max(cq_vol, 1e-6)
        mesh_checks[key] = {
            "stl_path": str(stl_path),
            "is_watertight": bool(tm.is_watertight),
            "cadquery_volume_mm3": round(cq_vol, 2),
            "trimesh_volume_mm3": round(tm_vol, 2),
            "volume_rel_error": round(rel_err, 5),
            "bounds_mm": tm.bounds.round(2).tolist(),
        }

    meta = {"design": parts["summary"], "mesh_checks": mesh_checks}
    (out_dir / f"{name}_design.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
