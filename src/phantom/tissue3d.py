"""Interactive 3D tissue-vessel-probe-needle mechanics & ultrasound coupling (SIMULATED)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from phantom.needle import vein_compressed_area_ratio

# Literature-inspired proxy presets (NOT lab measurements; LAB DATA NEEDED for casting).
MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    "PVA-c Hydrogel (Nisar 2020 proxy)": {
        "c_m_s": 1540.0,
        "alpha_db_cm_mhz": 0.50,
        "wall_stiffness_kpa": 25.0,
        "scatter": 1.0,
        "note": "SIMULATED proxy matching IEC 61685 soft-tissue sound speed (~1540 m/s).",
    },
    "SonoGuar Guar-Borax (Bikkani 2026 proxy)": {
        "c_m_s": 1525.0,
        "alpha_db_cm_mhz": 0.45,
        "wall_stiffness_kpa": 22.0,
        "scatter": 1.15,
        "note": "SIMULATED proxy for self-healing guar-borax matrix.",
    },
    "Pure Silicone Bulk (1000 m/s Pitfall)": {
        "c_m_s": 1000.0,
        "alpha_db_cm_mhz": 1.15,
        "wall_stiffness_kpa": 48.0,
        "scatter": 0.85,
        "note": "SIMULATED comparison showing 1.54x apparent-depth distortion at c=1000 m/s.",
    },
}


def vessel_segments_3d(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build 3D polyline centerline segments (x, y, z, radius_mm) from phantom YAML config."""
    half_len = float(cfg["block"]["length_mm"]) / 2.0
    segs: list[dict[str, Any]] = []
    for v in cfg["vessels"]:
        d = float(v["diameter_mm"])
        r = d / 2.0
        zc = float(v["depth_to_top_mm"]) + r
        y0 = float(v.get("y_offset_mm", 0.0))
        kind = str(v.get("kind", "vein"))
        shape = str(v.get("shape", "straight"))
        bleed = float(v.get("air_bleed_z_offset_mm", 0.0))

        if shape == "bifurcation":
            bx = float(v.get("bifurcation_x_mm", 0.0))
            bd = float(v.get("branch_diameter_mm", d * 0.7))
            spread = float(v.get("branch_spread_y_mm", 12.0))
            segs.append(
                {
                    "id": f"{v['id']}_trunk",
                    "kind": kind,
                    "r_mm": r,
                    "p0": [-half_len, y0, zc],
                    "p1": [bx, y0, zc - bleed * 0.3],
                }
            )
            for sgn, bname in ((-1.0, "neg"), (1.0, "pos")):
                segs.append(
                    {
                        "id": f"{v['id']}_{bname}",
                        "kind": kind,
                        "r_mm": bd / 2.0,
                        "p0": [bx, y0, zc - bleed * 0.3],
                        "p1": [half_len, y0 + sgn * spread, zc - bleed],
                    }
                )
        else:
            segs.append(
                {
                    "id": str(v["id"]),
                    "kind": kind,
                    "r_mm": r,
                    "p0": [-half_len, y0, zc + bleed * 0.5],
                    "p1": [half_len, y0, zc - bleed * 0.5],
                }
            )
    return segs


def _point_to_segment_distance_3d(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-9:
        return float(np.linalg.norm(pt - a)), a
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj)), proj


def _interpolate_vessel_at_x(seg: dict[str, Any], x_mm: float) -> tuple[float, float] | None:
    p0 = seg["p0"]
    p1 = seg["p1"]
    x0, x1 = float(p0[0]), float(p1[0])
    if x_mm < min(x0, x1) - 1e-6 or x_mm > max(x0, x1) + 1e-6 or abs(x1 - x0) < 1e-6:
        return None
    t = (x_mm - x0) / (x1 - x0)
    y = float(p0[1] + t * (p1[1] - p0[1]))
    z = float(p0[2] + t * (p1[2] - p0[2]))
    return y, z


def compute_3d_interaction_state(
    cfg: dict[str, Any],
    *,
    probe_x_mm: float = 0.0,
    probe_y_mm: float = 0.0,
    probe_pressure_kpa: float = 0.0,
    wall_stiffness_kpa: float = 25.0,
    c_m_s: float = 1540.0,
    needle_entry_x_mm: float = 0.0,
    needle_entry_y_mm: float = -12.0,
    needle_pitch_deg: float = 42.0,
    needle_yaw_deg: float = 0.0,
    needle_depth_mm: float = 18.0,
    needle_od_mm: float = 1.27,
) -> dict[str, Any]:
    """Compute coupled 3D deformation, needle tip pose, vessel intersection, and B-mode slice specs."""
    block = cfg["block"]
    length_mm = float(block["length_mm"])
    width_mm = float(block["width_mm"])
    height_mm = float(block["height_mm"])
    skin_mm = float(block.get("skin_thickness_mm", 1.0))
    footprint = cfg["acoustics"].get("probe_footprint_mm", [40.0, 10.0])

    # Surface indentation directly under ultrasound probe footprint
    indent_mm = min(4.5, 0.14 * max(probe_pressure_kpa, 0.0) * (25.0 / max(wall_stiffness_kpa, 5.0)))
    vein_ratio = vein_compressed_area_ratio(probe_pressure_kpa, wall_stiffness_kpa)
    artery_ratio = vein_compressed_area_ratio(probe_pressure_kpa, wall_stiffness_kpa * 4.5)

    pitch = math.radians(needle_pitch_deg)
    yaw = math.radians(needle_yaw_deg)
    # Direction vector: tilts downward (+Z) and laterally (+Y toward probe midline)
    dir_vec = np.array(
        [
            math.cos(pitch) * math.sin(yaw),
            math.cos(pitch) * math.cos(yaw),
            math.sin(pitch),
        ],
        dtype=float,
    )
    entry = np.array([needle_entry_x_mm, needle_entry_y_mm, 0.0], dtype=float)
    tip = entry + max(needle_depth_mm, 0.0) * dir_vec

    # Acoustic apparent tip depth when scanner assumes c=1540 m/s
    sos_scale = 1540.0 / max(c_m_s, 200.0)
    apparent_tip_z_mm = float(tip[2] * sos_scale)

    segs = vessel_segments_3d(cfg)
    active_segs: list[dict[str, Any]] = []
    slice_vessels_spec: list[dict[str, Any]] = []
    nearest_dist = float("inf")
    nearest_id = ""
    hit_event = "IN_TISSUE" if 0.0 <= tip[2] <= height_mm else "OUT_OF_BLOCK"

    for seg in segs:
        kind = seg["kind"]
        ratio = artery_ratio if kind == "artery" else vein_ratio
        # Compress locally near probe_x_mm; restore away from probe
        p0 = np.array(seg["p0"], dtype=float)
        p1 = np.array(seg["p1"], dtype=float)
        mid_x = 0.5 * (p0[0] + p1[0])
        dx_probe = min(abs(probe_x_mm - mid_x), 60.0)
        local_weight = math.exp(-0.5 * (dx_probe / 28.0) ** 2)
        eff_ratio = 1.0 - local_weight * (1.0 - ratio)

        rz = float(seg["r_mm"]) * eff_ratio
        ry = float(seg["r_mm"]) / math.sqrt(max(eff_ratio, 0.25))

        dist_c, _ = _point_to_segment_distance_3d(tip, p0, p1)
        clearance = dist_c - 0.5 * (rz + ry)
        if clearance < nearest_dist:
            nearest_dist = clearance
            nearest_id = seg["id"]
        if dist_c <= max(rz, 0.5):
            hit_event = "ARTERY_HIT_HAZARD" if kind == "artery" else "INSIDE_VEIN_LUMEN"

        active_segs.append(
            {
                "id": seg["id"],
                "kind": kind,
                "p0": seg["p0"],
                "p1": seg["p1"],
                "r_y_mm": round(ry, 3),
                "r_z_mm": round(rz, 3),
            }
        )

        # Check intersection with transverse US scan plane at X = probe_x_mm
        yz = _interpolate_vessel_at_x(seg, probe_x_mm)
        if yz is not None:
            vy, vz = yz
            if abs(vy - probe_y_mm) <= 22.0:
                slice_vessels_spec.append(
                    {
                        "id": seg["id"],
                        "kind": kind,
                        "diameter_mm": round(2.0 * rz, 3),
                        "lateral_diameter_mm": round(2.0 * ry, 3),
                        "depth_to_top_mm": round(max(1.5, vz - rz - indent_mm * 0.35), 3),
                        "x_mm": round(vy - probe_y_mm, 3),
                        "slope": 0.0,
                    }
                )

    # Analytic puncture axial force estimate at tip depth (aligned with needle.py)
    if tip[2] <= 0.0:
        force_n = 0.0
    elif tip[2] < skin_mm:
        force_n = 1.44 * needle_od_mm * (tip[2] / max(skin_mm, 0.5)) ** 2
    else:
        force_n = 0.30 * needle_od_mm + 0.035 * tip[2] + (0.45 if hit_event == "INSIDE_VEIN_LUMEN" else 0.0)

    landmarks = cfg.get("landmarks", {})
    return {
        "phantom_name": str(cfg.get("phantom_name", "phantom")),
        "block": {
            "length_mm": length_mm,
            "width_mm": width_mm,
            "height_mm": height_mm,
            "skin_thickness_mm": skin_mm,
            "indent_mm": round(indent_mm, 3),
        },
        "probe": {
            "x_mm": probe_x_mm,
            "y_mm": probe_y_mm,
            "footprint_mm": [float(footprint[0]), float(footprint[1])],
            "pressure_kpa": probe_pressure_kpa,
        },
        "compression": {
            "vein_area_ratio": round(vein_ratio, 3),
            "artery_area_ratio": round(artery_ratio, 3),
        },
        "needle": {
            "entry": [round(float(v), 2) for v in entry],
            "tip": [round(float(v), 2) for v in tip],
            "apparent_tip_z_mm": round(apparent_tip_z_mm, 2),
            "sos_scale": round(sos_scale, 3),
            "od_mm": needle_od_mm,
            "axial_force_N": round(float(force_n), 3),
            "nearest_vessel": nearest_id,
            "clearance_mm": round(float(nearest_dist), 2),
            "status": hit_event,
        },
        "vessels": active_segs,
        "slice_vessels_spec": slice_vessels_spec,
        "landmarks": {
            "trachea_approx_y_mm": float(landmarks["trachea_approx_y_mm"]) if "trachea_approx_y_mm" in landmarks else None,
            "clavicle_end_x_mm": float(landmarks["clavicle_end_x_mm"]) if "clavicle_end_x_mm" in landmarks else None,
        },
    }


def load_segthy_3d_sample_points(
    segthy_dir: Path = Path("data/raw/segthy"),
    max_points: int = 1200,
) -> dict[str, Any] | None:
    """Optionally extract downsampled 3D carotid & jugular point clouds from one SegThy NIfTI mask."""
    jsonl = segthy_dir / "us_train.jsonl"
    if not jsonl.exists():
        return None
    try:
        import nibabel as nib

        first = json.loads(jsonl.read_text(encoding="utf-8").splitlines()[0])
        msk_path = segthy_dir / first["mask"]
        if not msk_path.exists():
            return None
        img = nib.load(str(msk_path))
        arr = np.asarray(img.dataobj)
        zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        pts: dict[str, list[list[float]]] = {}
        for name, ids in (("carotid", (2, 4)), ("jugular", (3, 5))):
            coords = np.argwhere(np.isin(arr, ids))
            if len(coords) > max_points // 2:
                step = max(1, len(coords) // (max_points // 2))
                coords = coords[::step]
            if len(coords):
                mm = coords.astype(float) * np.array(zooms)[None, :]
                mm -= mm.mean(axis=0, keepdims=True)
                pts[name] = np.round(mm, 2).tolist()
            else:
                pts[name] = []
        return {"subject": first.get("subject_id", "001"), "mask_file": first["mask"], "points_mm": pts}
    except (OSError, ValueError, KeyError, ImportError):
        return None


def render_3d_html(state: dict[str, Any], height_px: int = 560) -> str:
    """Build a self-contained offline HTML5 Canvas 3D interactive viewer for the tissue state."""
    payload = json.dumps(state)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{ margin:0; padding:0; background:#0b101b; color:#e5ecf6; font-family:ui-sans-serif,system-ui,sans-serif; overflow:hidden; }}
  #wrap {{ position:relative; width:100%; height:{height_px}px; }}
  canvas {{ width:100%; height:100%; display:block; cursor:grab; }}
  canvas:active {{ cursor:grabbing; }}
  #hud {{ position:absolute; top:10px; left:12px; background:rgba(11,16,27,0.82); border:1px solid #26324a; border-radius:8px; padding:8px 12px; font-size:12px; line-height:1.45; pointer-events:none; }}
  #legend {{ position:absolute; bottom:10px; left:12px; background:rgba(11,16,27,0.82); border:1px solid #26324a; border-radius:8px; padding:6px 10px; font-size:11px; display:flex; gap:12px; pointer-events:none; }}
  .dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; vertical-align:middle; }}
  .badge {{ font-weight:700; padding:1px 6px; border-radius:4px; }}
  .ok {{ background:#114b33; color:#6ef2b2; }}
  .warn {{ background:#5c1922; color:#ff8d99; }}
  .mid {{ background:#1f2d47; color:#9ec5fe; }}
</style>
</head>
<body>
<div id="wrap">
  <canvas id="cv"></canvas>
  <div id="hud"></div>
  <div id="legend">
    <span><i class="dot" style="background:#38bdf8"></i>Vein (collapsible)</span>
    <span><i class="dot" style="background:#f43f5e"></i>Artery (stiff)</span>
    <span><i class="dot" style="background:#22c55e"></i>Needle &amp; True Tip</span>
    <span><i class="dot" style="background:#f59e0b"></i>US Apparent Tip ({state["needle"]["sos_scale"]}x)</span>
    <span><i class="dot" style="background:#a78bfa"></i>US Scan Plane</span>
    <span style="color:#94a3b8">Drag: Orbit &middot; Wheel: Zoom</span>
  </div>
</div>
<script>
const S = {payload};
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const hud = document.getElementById('hud');

let yaw = -0.62, pitch = 0.42, zoom = 1.0, dragging = false, lx = 0, ly = 0;

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  cv.width = cv.clientWidth * dpr;
  cv.height = cv.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener('resize', () => {{ resize(); draw(); }});
cv.addEventListener('mousedown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  yaw += (e.clientX - lx) * 0.008;
  pitch = Math.max(-1.35, Math.min(1.35, pitch + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY;
  draw();
}});
cv.addEventListener('wheel', e => {{
  e.preventDefault();
  zoom = Math.max(0.55, Math.min(2.4, zoom * (e.deltaY > 0 ? 0.93 : 1.07)));
  draw();
}}, {{ passive: false }});

function proj(x, y, z) {{
  // Center Z around block mid-depth; invert Z so skin (0) is up in view
  const zc = -(z - S.block.height_mm * 0.45);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = x * cy - y * sy;
  const y1 = x * sy + y * cy;
  const z2 = zc * cp - y1 * sp;
  const y2 = zc * sp + y1 * cp;
  const scale = (Math.min(cv.clientWidth, cv.clientHeight) / (S.block.length_mm * 1.15)) * zoom;
  const persp = 520 / (520 - y2);
  return {{
    u: cv.clientWidth * 0.5 + x1 * scale * persp,
    v: cv.clientHeight * 0.52 - z2 * scale * persp,
    depth: y2
  }};
}}

function line3(a, b, color, w=1.5, dash=[]) {{
  const p = proj(a[0], a[1], a[2]), q = proj(b[0], b[1], b[2]);
  ctx.save();
  ctx.strokeStyle = color; ctx.lineWidth = w;
  if (dash.length) ctx.setLineDash(dash);
  ctx.beginPath(); ctx.moveTo(p.u, p.v); ctx.lineTo(q.u, q.v); ctx.stroke();
  ctx.restore();
}}

function poly3(pts, fill, stroke, w=1) {{
  const ps = pts.map(p => proj(p[0], p[1], p[2]));
  ctx.save();
  ctx.beginPath();
  ps.forEach((p, i) => i ? ctx.lineTo(p.u, p.v) : ctx.moveTo(p.u, p.v));
  ctx.closePath();
  if (fill) {{ ctx.fillStyle = fill; ctx.fill(); }}
  if (stroke) {{ ctx.strokeStyle = stroke; ctx.lineWidth = w; ctx.stroke(); }}
  ctx.restore();
}}

function drawTube(seg) {{
  const steps = 14, rings = 12;
  const isArt = seg.kind === 'artery';
  const stroke = isArt ? 'rgba(244,63,94,0.85)' : 'rgba(56,189,248,0.85)';
  const fill = isArt ? 'rgba(244,63,94,0.22)' : 'rgba(56,189,248,0.22)';
  let prevRing = null;
  for (let i = 0; i <= steps; i++) {{
    const t = i / steps;
    const cx = seg.p0[0] + t * (seg.p1[0] - seg.p0[0]);
    const cy = seg.p0[1] + t * (seg.p1[1] - seg.p0[1]);
    const cz = seg.p0[2] + t * (seg.p1[2] - seg.p0[2]);
    const ring = [];
    for (let j = 0; j < rings; j++) {{
      const ang = (j / rings) * Math.PI * 2;
      ring.push([cx, cy + seg.r_y_mm * Math.cos(ang), cz + seg.r_z_mm * Math.sin(ang)]);
    }}
    if (i === 0 || i === steps || i === Math.floor(steps / 2)) {{
      poly3(ring, fill, stroke, 1.3);
    }}
    if (prevRing) {{
      for (let j = 0; j < rings; j += 3) {{
        line3(prevRing[j], ring[j], stroke, 0.9);
      }}
    }}
    prevRing = ring;
  }}
}}

function draw() {{
  ctx.clearRect(0, 0, cv.clientWidth, cv.clientHeight);
  const hx = S.block.length_mm / 2, hy = S.block.width_mm / 2, hz = S.block.height_mm;
  const sk = S.block.skin_thickness_mm;

  // Tissue block top, skin boundary, and bottom box
  const topPts = [[-hx,-hy,0],[hx,-hy,0],[hx,hy,0],[-hx,hy,0]];
  const skPts = [[-hx,-hy,sk],[hx,-hy,sk],[hx,hy,sk],[-hx,hy,sk]];
  const botPts = [[-hx,-hy,hz],[hx,-hy,hz],[hx,hy,hz],[-hx,hy,hz]];
  poly3(botPts, 'rgba(30,41,59,0.28)', 'rgba(100,116,139,0.45)', 1);
  poly3(topPts, 'rgba(248,196,170,0.10)', 'rgba(148,163,184,0.65)', 1.2);
  poly3(skPts, null, 'rgba(248,196,170,0.28)', 0.9);
  for (let k = 0; k < 4; k++) line3(topPts[k], botPts[k], 'rgba(100,116,139,0.45)', 1);

  // Landmarks (trachea / clavicle on Stage 2)
  if (S.landmarks.trachea_approx_y_mm !== null) {{
    const ty = S.landmarks.trachea_approx_y_mm;
    const trPts = [];
    for (let j = 0; j < 14; j++) {{
      const a = (j / 14) * Math.PI * 2;
      trPts.push([-hx * 0.6, ty + 7 * Math.cos(a), 18 + 7 * Math.sin(a)]);
    }}
    poly3(trPts, 'rgba(226,232,240,0.15)', 'rgba(226,232,240,0.45)', 1.1);
    line3([-hx * 0.8, ty, 18], [hx * 0.8, ty, 18], 'rgba(226,232,240,0.4)', 1.5, [4, 4]);
  }}

  // Vessels (compressed under probe)
  S.vessels.forEach(drawTube);

  // Ultrasound transverse scan slice at probe X
  const px = S.probe.x_mm, py = S.probe.y_mm;
  const fp = S.probe.footprint_mm; // [lateral, elevation]
  const halfLat = fp[0] / 2, halfEl = fp[1] / 2;
  const ind = S.block.indent_mm;
  poly3(
    [[px, py - halfLat, ind], [px, py + halfLat, ind], [px, py + halfLat, hz], [px, py - halfLat, hz]],
    'rgba(167,139,250,0.13)', 'rgba(167,139,250,0.75)', 1.4
  );

  // Probe housing above skin (indented by ind)
  const ph = 14;
  const pBot = [[px-halfEl, py-halfLat, ind], [px+halfEl, py-halfLat, ind], [px+halfEl, py+halfLat, ind], [px-halfEl, py+halfLat, ind]];
  const pTop = [[px-halfEl, py-halfLat, ind-ph], [px+halfEl, py-halfLat, ind-ph], [px+halfEl, py+halfLat, ind-ph], [px-halfEl, py+halfLat, ind-ph]];
  poly3(pBot, 'rgba(139,92,246,0.35)', '#c4b5fd', 1.5);
  poly3(pTop, 'rgba(91,33,182,0.55)', '#ddd6fe', 1.2);
  for (let k = 0; k < 4; k++) line3(pBot[k], pTop[k], '#c4b5fd', 1.2);

  // Needle shaft + true tip + US-apparent tip ghost
  const n = S.needle;
  const ext = [
    n.entry[0] - (n.tip[0] - n.entry[0]) * 0.45,
    n.entry[1] - (n.tip[1] - n.entry[1]) * 0.45,
    n.entry[2] - (n.tip[2] - n.entry[2]) * 0.45
  ];
  line3(ext, n.entry, '#94a3b8', 2.4);
  line3(n.entry, n.tip, '#22c55e', 3.0);
  const pt = proj(n.tip[0], n.tip[1], n.tip[2]);
  ctx.fillStyle = '#4ade80';
  ctx.beginPath(); ctx.arc(pt.u, pt.v, 5.2, 0, Math.PI * 2); ctx.fill();

  if (Math.abs(n.apparent_tip_z_mm - n.tip[2]) > 0.35) {{
    const pa = proj(n.tip[0], n.tip[1], n.apparent_tip_z_mm);
    line3(n.tip, [n.tip[0], n.tip[1], n.apparent_tip_z_mm], '#f59e0b', 1.2, [3, 3]);
    ctx.fillStyle = '#fbbf24';
    ctx.beginPath(); ctx.arc(pa.u, pa.v, 4.5, 0, Math.PI * 2); ctx.fill();
  }}

  const stCls = n.status === 'INSIDE_VEIN_LUMEN' ? 'ok' : (n.status.includes('HAZARD') ? 'warn' : 'mid');
  hud.innerHTML =
    `<b>${{S.phantom_name}}</b> (SIMULATED 3D)<br>` +
    `Probe X=${{px.toFixed(1)}} mm, Y=${{py.toFixed(1)}} mm | Indent=${{ind.toFixed(2)}} mm | Vein ratio=${{S.compression.vein_area_ratio}}<br>` +
    `Tip=(${{n.tip[0]}}, ${{n.tip[1]}}, ${{n.tip[2]}}) mm | Apparent Z=${{n.apparent_tip_z_mm}} mm (${{n.sos_scale}}x)<br>` +
    `Force=${{n.axial_force_N}} N | Nearest=${{n.nearest_vessel}} (${{n.clearance_mm}} mm) <span class="badge ${{stCls}}">${{n.status}}</span>`;
}}

resize();
draw();
</script>
</body>
</html>"""
