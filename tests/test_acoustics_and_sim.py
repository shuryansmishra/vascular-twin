import numpy as np

from phantom.acoustics import (
    check_speed_of_sound_shift,
    compute_cnr_db,
    simulate_bmode,
    simulate_kwave_level2,
    simulate_kwave_neck_pair,
)
from phantom.metrics import bootstrap_ci, dice_score, hd95_mm


def test_simulate_bmode_short_and_long_axis():
    rng = np.random.default_rng(0)
    for view in ("short", "long"):
        im, mask = simulate_bmode(rng, view=view, n_vessels=2)
        assert im.shape == (192, 256)
        assert mask.shape == (192, 256)
        assert im.dtype == np.float32
        assert mask.dtype == np.uint8
        assert 0.0 <= float(im.min()) <= float(im.max()) <= 1.0
        assert mask.sum() > 50
        # Anechoic lumen should be darker on average than tissue background
        assert im[mask > 0].mean() < im[mask == 0].mean()
        assert compute_cnr_db(im, mask) > 0.0


def test_speed_of_sound_depth_shift_154x():
    res = check_speed_of_sound_shift(seed=5)
    assert 1.48 <= res["ratio"] <= 1.60, f"Expected ~1.54 depth ratio, got {res}"


def test_kwave_level2_cpu_runs_cleanly():
    res = simulate_kwave_level2(out_png=None, nx=48, ny=48, dx_m=0.5e-3, f0_hz=1.5e6)
    assert res["status"] == "SIMULATED_KWAVE_CPU_OK"
    assert res["rf_max_pa"] > 0.0


def test_kwave_neck_pair_runs_cleanly():
    res = simulate_kwave_neck_pair(out_png=None, nx=48, ny=64, dx_m=0.5e-3, f0_hz=1.5e6)
    assert res["status"] == "SIMULATED_KWAVE_NECK_CPU_OK"
    assert res["rf_max_pa"] > 0.0


def test_metrics_dice_hd95_and_bootstrap():
    a = np.zeros((32, 32), dtype=np.uint8)
    b = np.zeros((32, 32), dtype=np.uint8)
    a[8:16, 8:16] = 1
    b[8:16, 10:18] = 1
    assert 0.7 < dice_score(a, b) < 0.8
    assert hd95_mm(a, a) == 0.0
    assert hd95_mm(a, b, spacing_mm=(0.5, 0.5)) > 0.0
    ci = bootstrap_ci([0.8, 0.85, 0.9])
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
