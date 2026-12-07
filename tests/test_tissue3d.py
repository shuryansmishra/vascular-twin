from pathlib import Path

from phantom.geometry import load_design_config
from phantom.tissue3d import (
    MATERIAL_PRESETS,
    compute_3d_interaction_state,
    render_3d_html,
    vessel_segments_3d,
)


def test_vessel_segments_3d_stages():
    periph = load_design_config(Path("configs/design_peripheral.yaml"))
    neck = load_design_config(Path("configs/design_neck.yaml"))
    segs_p = vessel_segments_3d(periph)
    segs_n = vessel_segments_3d(neck)
    # Peripheral has 2 straight + 1 bifurcation (1 trunk + 2 branches) = 5 segments
    assert len(segs_p) == 5
    # Neck has IJV + Carotid
    assert len(segs_n) == 2


def test_3d_interaction_compression_and_vein_cannulation():
    neck = load_design_config(Path("configs/design_neck.yaml"))
    # Aim directly at internal jugular vein center (y=-4.66, top=11.4, d=5.946 -> z~14.37 mm)
    st = compute_3d_interaction_state(
        neck,
        probe_x_mm=0.0,
        probe_y_mm=0.0,
        probe_pressure_kpa=25.0,
        wall_stiffness_kpa=25.0,
        c_m_s=1000.0,
        needle_entry_x_mm=0.0,
        needle_entry_y_mm=-19.03,
        needle_pitch_deg=45.0,
        needle_yaw_deg=0.0,
        needle_depth_mm=20.32,
        needle_od_mm=1.27,
    )
    # At 25 kPa and 25 kPa stiffness, vein compresses 0.50x whereas stiffer artery retains ~0.82x
    assert st["compression"]["vein_area_ratio"] == 0.5
    assert st["compression"]["artery_area_ratio"] > 0.75
    assert st["needle"]["status"] == "INSIDE_VEIN_LUMEN"
    assert st["needle"]["sos_scale"] == 1.54
    assert st["needle"]["apparent_tip_z_mm"] > st["needle"]["tip"][2]

    html = render_3d_html(st)
    assert "<canvas" in html
    assert "http://" not in html and "https://" not in html
    assert "PVA-c Hydrogel (Nisar 2020 proxy)" in MATERIAL_PRESETS
