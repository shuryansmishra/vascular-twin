"""Interactive Streamlit web portal for the Vascular Phantom Digital Twin (SIMULATED)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.patches import Circle

from phantom.acoustics import (
    DEFAULT_PX_MM,
    DEFAULT_W,
    compute_cnr_db,
    measure_displayed_depth_mm,
    simulate_bmode,
    simulate_kwave_level2,
    simulate_kwave_neck_pair,
)
from phantom.geometry import load_design_config
from phantom.needle import (
    NeedleEnv,
    heuristic_controller,
    simulate_force_trace,
    vein_compressed_area_ratio,
)
from phantom.rules import evaluate_design_rules
from phantom.tissue3d import (
    MATERIAL_PRESETS,
    compute_3d_interaction_state,
    load_segthy_3d_sample_points,
    render_3d_html,
)

NEEDLE_GAUGES_MM = {"18G (1.27 mm)": 1.27, "20G (0.91 mm)": 0.91, "21G (0.82 mm)": 0.82}


def build_vessels_spec(cfg: dict[str, Any], view: str) -> list[dict[str, float]]:
    """Convert phantom YAML vessel specs into simulator vessel entries."""
    return [
        {
            "diameter_mm": float(v["diameter_mm"]),
            "depth_to_top_mm": float(v["depth_to_top_mm"]),
            "x_mm": float(v.get("y_offset_mm", 0.0)) * 0.35,
            "slope": 0.03 if view == "long" else 0.0,
        }
        for v in cfg["vessels"]
    ]


def simulate_needle_episode(noise_mm: float, seed: int) -> dict[str, Any]:
    """Run one in-silico NeedleEnv rollout using the closed-loop heuristic controller."""
    env = NeedleEnv(noise=noise_mm, seed=seed)
    obs, _ = env.reset(seed=seed)
    xs, ys = [env.tx], [env.ty]
    done = trunc = False
    outcome = "running"
    while not (done or trunc):
        obs, _, done, trunc, info = env.step(heuristic_controller(obs))
        xs.append(env.tx)
        ys.append(env.ty)
        if "event" in info:
            outcome = str(info["event"])
    if trunc and outcome == "running":
        outcome = "timeout"
    return {
        "xs": xs,
        "ys": ys,
        "vx": env.vx,
        "vy": env.vy,
        "vr": env.vr,
        "ax": env.ax,
        "ay": env.ay,
        "ar": env.ar,
        "bias": env.bias,
        "steps": env.t,
        "outcome": outcome,
    }


def _render_3d_interaction_tab(
    live_cfg: dict[str, Any],
    *,
    c_m_s: float,
    f_mhz: float,
    alpha: float,
    needle_od: float,
    wall_stiffness_kpa: float,
) -> None:
    st.subheader("Interactive 3D Tissue–Vessel–Probe–Needle Simulator (SIMULATED)")
    c_l, c_r = st.columns([1.45, 1.0])
    with c_l:
        r1, r2, r3 = st.columns(3)
        half_len = float(live_cfg["block"]["length_mm"]) / 2.0 - 10.0
        probe_x = r1.slider("Probe X (along vessel, mm)", -half_len, half_len, 0.0, 2.0)
        probe_y = r2.slider("Probe Y (lateral, mm)", -35.0, 35.0, 0.0, 1.0)
        pressure = r3.slider("Probe Pressure (kPa)", 0.0, 40.0, 10.0, 2.0)

        n1, n2, n3, n4 = st.columns(4)
        entry_y = n1.slider("Needle Entry Y (mm)", -30.0, 30.0, -16.0, 1.0)
        entry_x = n2.slider("Needle Entry X (mm)", -40.0, 40.0, 0.0, 2.0)
        pitch_deg = n3.slider("Insertion Angle (deg)", 15.0, 65.0, 42.0, 1.0)
        depth_mm = n4.slider("Needle Advance (mm)", 0.0, 35.0, 20.0, 1.0)
        yaw_deg = st.slider("Needle Lateral Yaw (deg)", -25.0, 25.0, 0.0, 1.0)

        state3d = compute_3d_interaction_state(
            live_cfg,
            probe_x_mm=probe_x,
            probe_y_mm=probe_y,
            probe_pressure_kpa=pressure,
            wall_stiffness_kpa=wall_stiffness_kpa,
            c_m_s=c_m_s,
            needle_entry_x_mm=entry_x,
            needle_entry_y_mm=entry_y,
            needle_pitch_deg=pitch_deg,
            needle_yaw_deg=yaw_deg,
            needle_depth_mm=depth_mm,
            needle_od_mm=needle_od,
        )
        components.html(render_3d_html(state3d, height_px=520), height=530)

    with c_r:
        st.markdown("**Coupled Real-Time B-Mode Slice @ Probe X (SIMULATED)**")
        slice_specs = state3d["slice_vessels_spec"] or [
            {"diameter_mm": 6.0, "depth_to_top_mm": 10.0, "x_mm": 0.0, "slope": 0.0}
        ]
        im_s, m_s = simulate_bmode(
            np.random.default_rng(42),
            view="short",
            f=f_mhz,
            c=c_m_s,
            alpha_t=alpha,
            tgc=0.65,
            vessels_spec=slice_specs,
        )
        fig_s, ax_s = plt.subplots(figsize=(5.5, 3.9))
        ax_s.imshow(im_s, cmap="gray", vmin=0, vmax=1)
        ax_s.contour(m_s, levels=[0.5], colors="cyan", linewidths=0.8)

        tip = state3d["needle"]["tip"]
        if abs(tip[0] - probe_x) <= 6.0:
            col_px = DEFAULT_W / 2.0 + (tip[1] - probe_y) / DEFAULT_PX_MM
            row_px = state3d["needle"]["apparent_tip_z_mm"] / DEFAULT_PX_MM
            if 0 <= col_px < im_s.shape[1] and 0 <= row_px < im_s.shape[0]:
                ax_s.plot(col_px, row_px, "o", color="lime", markersize=7, label="US Needle Tip")
                ax_s.legend(fontsize=8, loc="lower right")
        cnr_s = compute_cnr_db(im_s, m_s)
        ax_s.set_title(
            f"SIMULATED Slice (X={probe_x:.0f} mm, P={pressure:.0f} kPa, CNR={cnr_s:.1f} dB)"
        )
        ax_s.axis("off")
        fig_s.tight_layout()
        st.pyplot(fig_s)
        plt.close(fig_s)

        k1, k2 = st.columns(2)
        k1.metric("Needle Tip Status", state3d["needle"]["status"])
        k2.metric("Axial Force (SIM)", f"{state3d['needle']['axial_force_N']} N")
        k3, k4 = st.columns(2)
        k3.metric("Vein Compression", f"{state3d['compression']['vein_area_ratio']}x")
        k4.metric("Nearest Vessel Clear.", f"{state3d['needle']['clearance_mm']} mm")

        if st.checkbox("Overlay Real SegThy 3D Volunteer Mask Sample", value=False):
            seg_pts = load_segthy_3d_sample_points()
            if seg_pts is None:
                st.info("SegThy NIfTI raw volume not found locally under data/raw/segthy/.")
            else:
                fig_3, ax_3 = plt.subplots(figsize=(5.5, 3.6), subplot_kw={"projection": "3d"})
                for cname, col in (("carotid", "crimson"), ("jugular", "dodgerblue")):
                    pts = np.asarray(seg_pts["points_mm"][cname])
                    if len(pts):
                        ax_3.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=3, c=col, alpha=0.5, label=cname)
                ax_3.set_title(f"Real SegThy Subject {seg_pts['subject']} (CC BY 4.0)")
                ax_3.set_xlabel("X (mm)")
                ax_3.set_ylabel("Y (mm)")
                ax_3.set_zlabel("Z (mm)")
                ax_3.legend(fontsize=8)
                fig_3.tight_layout()
                st.pyplot(fig_3)
                plt.close(fig_3)


def main() -> None:
    """Render the interactive multi-tab Digital Twin web portal."""
    st.set_page_config(page_title="Vascular Phantom Digital Twin Portal", layout="wide")
    st.title("Ultrasound-Guided Vascular Access Phantom — Digital Twin Portal")
    st.caption(
        "All ultrasound, 3D deformation, force, and RL previews are SIMULATED predictions. "
        "Physical phantom lab measurements remain LAB DATA NEEDED until collected."
    )

    cfg_choice = st.sidebar.selectbox(
        "Phantom Stage Config",
        ["configs/design_peripheral.yaml", "configs/design_neck.yaml"],
    )
    base_cfg = load_design_config(Path(cfg_choice))
    live_cfg = copy.deepcopy(base_cfg)

    preset_name = st.sidebar.selectbox("Literature Tissue Material Proxy", ["Config Default", *MATERIAL_PRESETS.keys()])
    preset = MATERIAL_PRESETS.get(preset_name)
    default_c = int(preset["c_m_s"]) if preset else int(base_cfg["acoustics"]["speed_of_sound_m_s"])
    default_alpha = float(preset["alpha_db_cm_mhz"]) if preset else float(base_cfg["acoustics"]["attenuation_db_cm_mhz"])
    default_stiff = float(preset["wall_stiffness_kpa"]) if preset else 25.0
    if preset:
        st.sidebar.caption(preset["note"])

    st.sidebar.subheader("Interactive Design & Acoustic Controls")
    c_m_s = st.sidebar.slider("Speed of Sound c (m/s)", 950, 1650, default_c, 10)
    f_mhz = st.sidebar.slider("Probe Frequency (MHz)", 5.0, 15.0, float(base_cfg["acoustics"]["probe_frequency_mhz"]), 0.5)
    alpha = st.sidebar.slider("Attenuation (dB/cm/MHz)", 0.2, 1.3, default_alpha, 0.05)
    wall_stiff = st.sidebar.slider("Vessel Wall Stiffness Proxy (kPa)", 10.0, 60.0, default_stiff, 2.5)
    gauge_label = st.sidebar.selectbox("Needle Gauge", list(NEEDLE_GAUGES_MM.keys()), index=0)
    needle_od = NEEDLE_GAUGES_MM[gauge_label]
    block_h = st.sidebar.slider("Block Height (mm)", 22.0, 60.0, float(base_cfg["block"]["height_mm"]), 1.0)

    live_cfg["acoustics"]["speed_of_sound_m_s"] = float(c_m_s)
    live_cfg["acoustics"]["probe_frequency_mhz"] = float(f_mhz)
    live_cfg["acoustics"]["attenuation_db_cm_mhz"] = float(alpha)
    live_cfg["design_rules"]["needle_od_mm"] = float(needle_od)
    live_cfg["block"]["height_mm"] = float(block_h)

    tab_3d, tab_cad, tab_us, tab_needle, tab_ai, tab_claims = st.tabs(
        [
            "3D Tissue Interaction (SIMULATED)",
            "CAD & Design Rules",
            "Ultrasound Sim (SIMULATED)",
            "Needle Mechanics & RL (SIMULATED)",
            "Vessel AI (E1 & E2)",
            "Claims & Lab Readiness",
        ]
    )

    with tab_3d:
        _render_3d_interaction_tab(
            live_cfg,
            c_m_s=float(c_m_s),
            f_mhz=float(f_mhz),
            alpha=float(alpha),
            needle_od=float(needle_od),
            wall_stiffness_kpa=float(wall_stiff),
        )

    with tab_cad:
        rules = evaluate_design_rules(live_cfg)
        n_pass = sum(1 for r in rules if r.status == "PASS")
        m1, m2, m3 = st.columns(3)
        m1.metric("Phantom Stage", str(live_cfg["phantom_name"]))
        m2.metric("Design Rules Passed", f"{n_pass} / {len(rules)}")
        m3.metric("Needle OD", f"{needle_od:.2f} mm")

        col_l, col_r = st.columns([1.2, 1.0])
        with col_l:
            st.subheader("Live Automated Design-Rule Checks")
            st.table(
                [
                    {"Rule": r.rule_id, "Check": r.description, "Value": r.value, "Limit": r.limit, "Status": r.status}
                    for r in rules
                ]
            )
        with col_r:
            st.subheader("Parametric CAD Preview & STL Export")
            pname = str(live_cfg["phantom_name"])
            prev_png = Path(f"reports/cad/{pname}_preview.png")
            if prev_png.exists():
                st.image(str(prev_png), caption=f"{pname} STL renders (tissue block, split mould, cores)")
            summary_json = Path("reports/cad/cad_summary.json")
            if summary_json.exists():
                cad_data = json.loads(summary_json.read_text(encoding="utf-8"))
                if pname in cad_data:
                    st.json(cad_data[pname])
            for stl in sorted(Path("reports/cad").glob(f"{pname}_*.stl")):
                st.download_button(
                    label=f"Download {stl.name}",
                    data=stl.read_bytes(),
                    file_name=stl.name,
                    mime="application/sla",
                    key=f"dl_{stl.name}",
                )

    with tab_us:
        st.subheader("Level-1 Interactive B-Mode Simulator (SIMULATED)")
        c_ctrl, c_plot = st.columns([1.0, 1.5])
        with c_ctrl:
            view = st.radio("Scan Plane", ["short", "long"], horizontal=True)
            tgc = st.slider("TGC Gain", 0.0, 1.0, 0.6, 0.1)
            scatter = st.slider("Scatter Scale", 0.5, 2.0, 1.0, 0.1)
            us_seed = int(st.number_input("Speckle Random Seed", min_value=0, max_value=9999, value=42, step=1))

            d_1540 = measure_displayed_depth_mm(1540.0, seed=5)
            d_cur = measure_displayed_depth_mm(float(c_m_s), seed=5)
            ratio = d_cur / max(d_1540, 1e-6)
            st.metric("1540 m/s Reference Depth", f"{d_1540:.2f} mm")
            st.metric(f"Apparent Depth @ {c_m_s} m/s", f"{d_cur:.2f} mm", delta=f"{ratio:.3f}x scale")

        vessels_spec = build_vessels_spec(live_cfg, view)
        im, mask = simulate_bmode(
            np.random.default_rng(us_seed),
            view=view,
            f=float(f_mhz),
            c=float(c_m_s),
            alpha_t=float(alpha),
            scatter=float(scatter),
            tgc=float(tgc),
            vessels_spec=vessels_spec,
        )
        cnr = compute_cnr_db(im, mask)
        with c_plot:
            fig_b, ax_b = plt.subplots(figsize=(6.8, 4.2))
            ax_b.imshow(im, cmap="gray", vmin=0, vmax=1)
            ax_b.contour(mask, levels=[0.5], colors="cyan", linewidths=0.8)
            ax_b.set_title(f"SIMULATED B-Mode ({view}, c={c_m_s} m/s, f={f_mhz} MHz, CNR={cnr:.1f} dB)")
            ax_b.axis("off")
            fig_b.tight_layout()
            st.pyplot(fig_b)
            plt.close(fig_b)

        st.divider()
        st.subheader("Level-2 Full-Wave k-Wave CPU Simulation (SIMULATED, GPL-3.0 Runtime)")
        kw_col1, kw_col2 = st.columns([1.0, 1.5])
        with kw_col1:
            kw_mode = st.selectbox("Level-2 Geometry", ["Single Vessel (96x96)", "Neck IJV + Carotid + Trachea (96x128)"])
            kw_f0 = st.slider("k-Wave Source f0 (MHz)", 1.0, 4.0, 2.0, 0.5)
            run_kw = st.button("Run Live k-Wave CPU Wave Simulation")
        with kw_col2:
            if run_kw:
                with st.spinner("Running kspaceFirstOrder2D on CPU (SIMULATED)..."):
                    out_live = Path("/tmp/live_kwave_SIMULATED.png")
                    if kw_mode.startswith("Single"):
                        res = simulate_kwave_level2(out_png=out_live, f0_hz=kw_f0 * 1e6)
                    else:
                        res = simulate_kwave_neck_pair(out_png=out_live, f0_hz=kw_f0 * 1e6)
                st.image(str(out_live), caption=f"Live SIMULATED k-Wave Output ({res['status']})")
                st.json(res)
            else:
                for img_p in sorted(Path("reports/sim").glob("level2_kwave*.png")):
                    st.image(str(img_p), caption=img_p.name)

    with tab_needle:
        st.subheader("Interactive Force-Depth, Venous Collapse & In-Silico Steering (SIMULATED)")
        nc1, nc2 = st.columns(2)
        with nc1:
            n_seed = int(st.number_input("Force/RL Seed", min_value=0, max_value=9999, value=7, step=1))
            max_d = st.slider("Max Insertion Depth (mm)", 15.0, 30.0, 22.0, 1.0)
            tr = simulate_force_trace(np.random.default_rng(n_seed), needle_od_mm=needle_od, max_depth_mm=max_d)
            fig_f, (ax_f1, ax_f2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
            ax_f1.plot(tr["depth_mm"], tr["force_N"], color="tab:blue")
            ax_f1.axvline(tr["vein_top_mm"], color="red", linestyle="--", label=f"Vein wall ({tr['vein_top_mm']:.1f} mm)")
            ax_f1.set_xlabel("Depth (mm)")
            ax_f1.set_ylabel("Force (N)")
            ax_f1.set_title(f"SIMULATED Needle Force ({gauge_label})")
            ax_f1.legend(fontsize=8)
            ax_f1.grid(alpha=0.3)

            pressures = np.linspace(0.0, 50.0, 51)
            ratios = [vein_compressed_area_ratio(float(p), wall_stiff) for p in pressures]
            ax_f2.plot(pressures, ratios, color="tab:purple")
            ax_f2.set_xlabel("Probe Pressure (kPa)")
            ax_f2.set_ylabel("Open Vein Area Ratio")
            ax_f2.set_title("SIMULATED IJV Compression vs Pressure")
            ax_f2.grid(alpha=0.3)
            fig_f.tight_layout()
            st.pyplot(fig_f)
            plt.close(fig_f)

        with nc2:
            noise_mm = st.slider("US Localization Noise (mm)", 0.5, 3.0, 1.5, 0.25)
            ep = simulate_needle_episode(noise_mm=noise_mm, seed=n_seed)
            fig_ep, ax_ep = plt.subplots(figsize=(5.5, 4.0))
            ax_ep.add_patch(Circle((ep["vx"], ep["vy"]), ep["vr"], color="tab:blue", alpha=0.35, label="Target Vein"))
            ax_ep.add_patch(Circle((ep["ax"], ep["ay"]), ep["ar"], color="tab:red", alpha=0.35, label="Carotid Hazard"))
            ax_ep.plot(ep["xs"], ep["ys"], "-o", markersize=3, color="lime", label=f"Tip ({ep['outcome']})")
            ax_ep.set_xlim(-22, 22)
            ax_ep.set_ylim(28, -2)
            ax_ep.set_xlabel("Lateral X (mm)")
            ax_ep.set_ylabel("Depth Y (mm)")
            ax_ep.set_title(f"SIMULATED 2D Needle Rollout (noise={noise_mm} mm, steps={ep['steps']})")
            ax_ep.legend(fontsize=8, loc="lower right")
            ax_ep.grid(alpha=0.25)
            fig_ep.tight_layout()
            st.pyplot(fig_ep)
            plt.close(fig_ep)

        e3_csv = Path("reports/e3/e3_results_SIMULATED.csv")
        e3_png = Path("reports/e3/e3_rl_vs_heuristic_SIMULATED.png")
        if e3_csv.exists():
            st.markdown("**Experiment E3 Benchmark (250k timesteps × 3 seeds × 300 episodes, SIMULATED)**")
            st.dataframe(pd.read_csv(e3_csv), use_container_width=True)
        if e3_png.exists():
            st.image(str(e3_png), caption="SIMULATED PPO vs Heuristic across ultrasound localization noise")

    with tab_ai:
        st.subheader("Experiment E1 (U-Net Pretraining) & E2 (Domain Gap)")
        domain_choice = st.selectbox("Dataset Results", ["REAL_MENDELEY", "REAL_SEGTHY", "SIMULATED_SMOKE"])
        sum_csv = Path(f"reports/e1/e1_summary_{domain_choice}.csv")
        curve_png = Path(f"reports/e1/e1_finetune_{domain_choice}.png")
        col_ai1, col_ai2 = st.columns(2)
        with col_ai1:
            if sum_csv.exists():
                st.dataframe(pd.read_csv(sum_csv), use_container_width=True)
            e2_csv = Path(f"reports/e2_domain_gap_{domain_choice}.csv")
            if not e2_csv.exists():
                e2_csv = Path("reports/e2_domain_gap.csv")
            if e2_csv.exists():
                st.markdown(f"**Domain Gap Table (`{e2_csv.name}`)**")
                st.dataframe(pd.read_csv(e2_csv), use_container_width=True)
        with col_ai2:
            if curve_png.exists():
                st.image(str(curve_png), caption=curve_png.name)

    with tab_claims:
        st.subheader("Claims Verification Ledger & Lab Status")
        claims_path = Path("docs/claims.md")
        if claims_path.exists():
            st.markdown(claims_path.read_text(encoding="utf-8"))
        lab_path = Path("reports/lab_summary.md")
        if lab_path.exists():
            st.divider()
            st.markdown(lab_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
