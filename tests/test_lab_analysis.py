from pathlib import Path

from scripts.analyze_lab_data import analyze_lab_directory


def test_analyze_lab_data_handles_empty_templates(tmp_path: Path):
    out_md = tmp_path / "lab_summary.md"
    summary = analyze_lab_directory(Path("lab_data"), Path("configs"), out_md)
    assert summary["acoustic"] == []
    assert summary["imaging_vs_cad"] == []
    text = out_md.read_text(encoding="utf-8")
    assert "LAB DATA NEEDED" in text


def test_analyze_lab_data_computes_stats_when_populated(tmp_path: Path):
    lab_dir = tmp_path / "lab_data"
    lab_dir.mkdir()
    (lab_dir / "acoustic_coupons.csv").write_text(
        "recipe_id,thickness_mm,time_of_flight_us,speed_m_s,attenuation_db_cm_mhz,frequency_mhz,operator,date,instrument\n"
        "R01,30.0,19.5,1538.0,0.48,10.0,op,2026-12-07,pulser\n"
        "R01,30.0,19.4,1546.0,0.52,10.0,op,2026-12-07,pulser\n",
        encoding="utf-8",
    )
    (lab_dir / "mechanical_coupons.csv").write_text("recipe_id,test,modulus_kpa,n\n", encoding="utf-8")
    (lab_dir / "needle_force_traces.csv").write_text("trace_id,depth_mm,force_N,needle_gauge\n", encoding="utf-8")
    (lab_dir / "durability_log.csv").write_text("phantom_id,puncture_count,leak,image_quality_note,weight_g,date\n", encoding="utf-8")
    (lab_dir / "imaging_validation.csv").write_text(
        "phantom_id,vessel_id,measured_diameter_mm,measured_depth_mm,cnr,scanner,probe,frequency_mhz\n"
        "P01,vein_5mm_shallow,5.2,7.8,14.5,DemoScanner,L12,10.0\n",
        encoding="utf-8",
    )
    out_md = tmp_path / "summary.md"
    summary = analyze_lab_directory(lab_dir, Path("configs"), out_md)
    assert summary["acoustic"][0]["speed_m_s_mean"] == 1542.0
    assert summary["imaging_vs_cad"][0]["diameter_abs_err_mm"] == 0.2
