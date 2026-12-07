from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.dashboard import build_vessels_spec, simulate_needle_episode
from phantom.geometry import load_design_config


def test_dashboard_helpers():
    cfg = load_design_config(Path("configs/design_peripheral.yaml"))
    specs = build_vessels_spec(cfg, "short")
    assert len(specs) == 3
    ep = simulate_needle_episode(noise_mm=1.0, seed=7)
    assert ep["steps"] >= 1
    assert ep["outcome"] in {"vein", "artery", "out", "timeout"}


def test_streamlit_portal_renders():
    app_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 6
