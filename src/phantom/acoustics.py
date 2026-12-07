"""Digital-twin ultrasound simulator (Level-1 analytic B-mode + Level-2 k-wave-python wave physics).

All outputs are SIMULATED predictions and must be labeled SIMULATED in filenames, plot titles, and tables.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

DEFAULT_H = 192
DEFAULT_W = 256
DEFAULT_PX_MM = 0.156  # ~40 mm lateral x 30 mm depth FOV


def build_acoustic_map(
    rng: np.random.Generator,
    view: str = "short",
    f_mhz: float | None = None,
    c_m_s: float | None = None,
    alpha_tissue: float | None = None,
    scatter_scale: float | None = None,
    n_vessels: int | None = None,
    vessels_spec: list[dict[str, Any]] | None = None,
    height: int = DEFAULT_H,
    width: int = DEFAULT_W,
    px_mm: float = DEFAULT_PX_MM,
) -> dict[str, Any]:
    """Construct pixelwise speed-of-sound, attenuation, scatter, and ground-truth lumen masks."""
    f_mhz = float(f_mhz if f_mhz is not None else rng.uniform(6.0, 12.0))
    c_m_s = float(c_m_s if c_m_s is not None else rng.choice([1540.0, 1540.0, 1500.0, 1580.0, 1000.0]))
    alpha_tissue = float(alpha_tissue if alpha_tissue is not None else rng.uniform(0.3, 0.8))
    scatter_scale = float(scatter_scale if scatter_scale is not None else rng.uniform(0.5, 2.0))

    rows = np.arange(height, dtype=np.float32)[:, None]
    cols = np.arange(width, dtype=np.float32)[None, :]
    # Scanner assumes c_assumed = 1540 m/s: displayed_depth = true_depth * 1540 / c
    # Hence 1 displayed row corresponds to dz_true = px_mm * (c / 1540) mm of true tissue depth
    dz_true = px_mm * (c_m_s / 1540.0)
    dt = rows * dz_true + 0.0 * cols
    x_lat = (cols - width / 2.0) * px_mm + 0.0 * rows

    lumen = np.zeros((height, width), dtype=bool)
    wall = np.zeros((height, width), dtype=bool)

    if vessels_spec is not None:
        specs = vessels_spec
    else:
        nv = int(n_vessels if n_vessels is not None else rng.integers(1, 4))
        specs = [
            {
                "diameter_mm": float(rng.uniform(5.0, 9.0)),
                "depth_to_top_mm": float(rng.uniform(7.5, 15.0)),
                "x_mm": float(rng.uniform(-12.0, 12.0)),
                "slope": float(rng.uniform(-0.08, 0.08)),
            }
            for _ in range(nv)
        ]

    for v in specs:
        r = float(v["diameter_mm"]) / 2.0
        cy = float(v["depth_to_top_mm"]) + r
        cx = float(v.get("x_mm", 0.0))
        slope = float(v.get("slope", 0.0))
        if view == "short":
            dist = np.hypot(x_lat - cx, dt - cy)
        else:
            dist = np.abs(dt - (cy + slope * x_lat))
        lumen |= dist < r
        wall |= (dist >= r) & (dist < r + 0.5)

    alpha_map = np.where(dt < 0.5, 1.0, alpha_tissue) * np.ones((height, width), dtype=np.float32)
    alpha_map[lumen] = 0.05

    scatter_map = np.where(dt < 0.5, 1.5, scatter_scale) * np.ones((height, width), dtype=np.float32)
    scatter_map[lumen] = 0.02 * scatter_scale
    scatter_map[wall] = 2.5 * scatter_scale

    speed_map = np.full((height, width), c_m_s, dtype=np.float32)
    speed_map[lumen] = 1540.0

    return {
        "f_mhz": f_mhz,
        "c_m_s": c_m_s,
        "dz_true_mm": dz_true,
        "px_mm": px_mm,
        "dt_mm": dt,
        "x_mm": x_lat,
        "lumen_mask": lumen,
        "wall_mask": wall,
        "alpha_map": alpha_map,
        "scatter_map": scatter_map,
        "speed_map": speed_map,
    }


def simulate_bmode(
    rng: np.random.Generator,
    view: str = "short",
    f: float | None = None,
    c: float | None = None,
    alpha_t: float | None = None,
    scatter: float | None = None,
    tgc: float | None = None,
    n_vessels: int | None = None,
    vessels_spec: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Level-1 fast CPU B-mode simulator returning (SIMULATED_image_float32, lumen_uint8_mask)."""
    tgc_val = float(rng.uniform(0.0, 1.0) if tgc is None else tgc)
    amap = build_acoustic_map(
        rng,
        view=view,
        f_mhz=f,
        c_m_s=c,
        alpha_tissue=alpha_t,
        scatter_scale=scatter,
        n_vessels=n_vessels,
        vessels_spec=vessels_spec,
    )
    h, w = amap["lumen_mask"].shape
    cum_loss_db = np.cumsum(amap["alpha_map"] * amap["f_mhz"] * 2.0 * amap["dz_true_mm"] / 10.0, axis=0)
    amp = (10.0 ** (-cum_loss_db / 20.0)) * (
        10.0 ** (tgc_val * 0.5 * amap["f_mhz"] * 2.0 * (amap["dt_mm"] / 10.0) / 20.0)
    )
    g1 = gaussian_filter(rng.normal(size=(h, w)), (0.9, 1.5))
    g2 = gaussian_filter(rng.normal(size=(h, w)), (0.9, 1.5))
    speckle = np.hypot(g1, g2)
    speckle /= max(float(speckle.mean()), 1e-6)

    db = 20.0 * np.log10(np.sqrt(amap["scatter_map"]) * amp * speckle + 1e-6)
    img = np.clip((db + rng.uniform(50.0, 65.0)) / 60.0, 0.0, 1.0) + rng.normal(0.0, 0.02, (h, w))
    return np.clip(img, 0.0, 1.0).astype(np.float32), amap["lumen_mask"].astype(np.uint8)


def measure_displayed_depth_mm(c_m_s: float, seed: int = 5) -> float:
    """Measure displayed centroid depth of a canonical centered vessel at given speed of sound."""
    rng = np.random.default_rng(seed)
    spec = [{"diameter_mm": 6.0, "depth_to_top_mm": 9.0, "x_mm": 0.0, "slope": 0.0}]
    _, mask = simulate_bmode(rng, view="short", f=8.0, c=c_m_s, vessels_spec=spec)
    ys = np.where(mask > 0)[0]
    if len(ys) == 0:
        return float("nan")
    return float(ys.mean() * DEFAULT_PX_MM)


def check_speed_of_sound_shift(seed: int = 5) -> dict[str, float]:
    """Verify displayed_depth(c=1000) / displayed_depth(c=1540) == ~1.54."""
    d_1540 = measure_displayed_depth_mm(1540.0, seed=seed)
    d_1000 = measure_displayed_depth_mm(1000.0, seed=seed)
    ratio = d_1000 / d_1540
    return {"depth_1540_mm": d_1540, "depth_1000_mm": d_1000, "ratio": ratio}


def compute_cnr_db(image: np.ndarray, lumen_mask: np.ndarray) -> float:
    """Compute Contrast-to-Noise Ratio (dB) between lumen and surrounding tissue."""
    lumen_vals = image[lumen_mask > 0]
    bg_vals = image[lumen_mask == 0]
    if len(lumen_vals) == 0 or len(bg_vals) == 0:
        return float("nan")
    num = abs(float(bg_vals.mean()) - float(lumen_vals.mean()))
    den = math.sqrt(0.5 * (float(bg_vals.var()) + float(lumen_vals.var())) + 1e-8)
    return float(20.0 * math.log10(max(num / den, 1e-6)))


def simulate_kwave_level2(
    out_png: Path | None = None,
    nx: int = 96,
    ny: int = 96,
    dx_m: float = 0.3e-3,
    f0_hz: float = 2.0e6,
) -> dict[str, Any]:
    """Level-2 wave-physics acoustic simulation using k-wave-python (GPL-3.0 runtime dependency).

    Uses a 2D k-Space grid with a tissue background (c=1540 m/s) and an anechoic vessel lumen
    to record backscattered pulse-echo RF pressure traces on CPU.
    """
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder
    from kwave.utils.signals import tone_burst

    kgrid = kWaveGrid([nx, ny], [dx_m, dx_m])
    c0 = 1540.0
    sound_speed = np.full((nx, ny), c0, dtype=np.float32)
    density = np.full((nx, ny), 1040.0, dtype=np.float32)

    # Embed a circular vessel lumen + echogenic wall at center-depth
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    cx, cy = int(nx * 0.52), int(ny * 0.5)
    r_px = round(3.0e-3 / dx_m)
    dist = np.hypot(xx - cx, yy - cy)
    # Slightly higher density scatterer wall, uniform blood lumen
    density[(dist >= r_px) & (dist < r_px + 2)] = 1220.0
    sound_speed[(dist >= r_px) & (dist < r_px + 2)] = 1600.0
    density[dist < r_px] = 1000.0
    sound_speed[dist < r_px] = 1540.0

    # Mild tissue speckle heterogeneity
    rng = np.random.default_rng(42)
    bg = dist >= (r_px + 2)
    density[bg] += rng.normal(0.0, 25.0, size=bg.sum()).astype(np.float32)

    medium = kWaveMedium(sound_speed=sound_speed, density=density, alpha_coeff=0.5, alpha_power=1.5)
    kgrid.makeTime(sound_speed)

    # Linear transducer strip near top edge (row x=12, inside PML=10)
    src_mask = np.zeros((nx, ny), dtype=bool)
    src_mask[12, 16 : ny - 16] = True
    source = kSource()
    source.p_mask = src_mask
    tb = tone_burst(1.0 / kgrid.dt, f0_hz, 3)
    source.p = 1e5 * tb

    sensor = kSensor(mask=src_mask, record=["p"])
    sensor_data = kspaceFirstOrder(
        kgrid,
        medium,
        source,
        sensor,
        pml_size=10,
        pml_inside=True,
        backend="python",
        device="cpu",
        dtype=np.float32,
        quiet=True,
    )
    rf = np.asarray(sensor_data["p"]) if isinstance(sensor_data, dict) else np.asarray(sensor_data)

    if out_png is not None:
        import matplotlib.pyplot as plt

        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].imshow(density.T if False else density, cmap="viridis", aspect="auto")
        axes[0].set_title("SIMULATED k-Wave Density Map (kg/m^3)")
        axes[0].set_xlabel("Lateral (px)")
        axes[0].set_ylabel("Depth (px)")

        env = np.abs(rf)
        env_db = 20.0 * np.log10(env / max(float(env.max()), 1e-12) + 1e-4)
        axes[1].imshow(env_db.T, cmap="gray", aspect="auto", vmin=-45, vmax=0)
        axes[1].set_title("SIMULATED k-Wave RF Envelope (dB)")
        axes[1].set_xlabel("Transducer Element")
        axes[1].set_ylabel("Time Step")
        fig.suptitle("SIMULATED Level-2 Wave-Physics Output (k-wave-python CPU)")
        fig.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)

    return {
        "rf_shape": list(rf.shape),
        "rf_max_pa": float(np.max(np.abs(rf))),
        "grid_shape": [nx, ny],
        "dx_mm": dx_m * 1000.0,
        "status": "SIMULATED_KWAVE_CPU_OK",
    }


def simulate_kwave_neck_pair(
    out_png: Path | None = None,
    nx: int = 96,
    ny: int = 128,
    dx_m: float = 0.35e-3,
    f0_hz: float = 2.0e6,
) -> dict[str, Any]:
    """Level-2 k-wave-python simulation of Stage-2 neck anatomy (IJV + Carotid + Trachea proxy)."""
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder
    from kwave.utils.signals import tone_burst

    kgrid = kWaveGrid([nx, ny], [dx_m, dx_m])
    sound_speed = np.full((nx, ny), 1540.0, dtype=np.float32)
    density = np.full((nx, ny), 1040.0, dtype=np.float32)

    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    # IJV (left-center, shallower, larger) & Carotid (center, slightly deeper, thicker wall)
    ijv_dist = np.hypot(xx - int(nx * 0.45), yy - int(ny * 0.35))
    car_dist = np.hypot(xx - int(nx * 0.52), yy - int(ny * 0.56))
    trachea_dist = np.hypot(xx - int(nx * 0.62), yy - int(ny * 0.80))

    r_ijv = round(4.5e-3 / dx_m)
    r_car = round(3.25e-3 / dx_m)
    r_tra = round(6.5e-3 / dx_m)

    for dist, r_px, wall_rho in ((ijv_dist, r_ijv, 1150.0), (car_dist, r_car, 1260.0)):
        density[(dist >= r_px) & (dist < r_px + 2)] = wall_rho
        sound_speed[(dist >= r_px) & (dist < r_px + 2)] = 1590.0
        density[dist < r_px] = 1000.0
        sound_speed[dist < r_px] = 1540.0

    # Rigid PLA/cartilage trachea proxy (strong acoustic impedance reflector)
    density[trachea_dist < r_tra] = 1240.0
    sound_speed[trachea_dist < r_tra] = 2100.0

    rng = np.random.default_rng(7)
    bg = (ijv_dist >= r_ijv + 2) & (car_dist >= r_car + 2) & (trachea_dist >= r_tra)
    density[bg] += rng.normal(0.0, 22.0, size=bg.sum()).astype(np.float32)

    medium = kWaveMedium(sound_speed=sound_speed, density=density, alpha_coeff=0.5, alpha_power=1.5)
    kgrid.makeTime(sound_speed)

    src_mask = np.zeros((nx, ny), dtype=bool)
    src_mask[12, 14 : ny - 14] = True
    source = kSource()
    source.p_mask = src_mask
    source.p = 1e5 * tone_burst(1.0 / kgrid.dt, f0_hz, 3)

    sensor = kSensor(mask=src_mask, record=["p"])
    sensor_data = kspaceFirstOrder(
        kgrid, medium, source, sensor,
        pml_size=10, pml_inside=True, backend="python", device="cpu", dtype=np.float32, quiet=True,
    )
    rf = np.asarray(sensor_data["p"]) if isinstance(sensor_data, dict) else np.asarray(sensor_data)

    if out_png is not None:
        import matplotlib.pyplot as plt

        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        axes[0].imshow(sound_speed, cmap="magma", aspect="auto")
        axes[0].set_title("SIMULATED Neck Map: IJV + Carotid + Trachea (c m/s)")
        axes[0].set_xlabel("Lateral (px)")
        axes[0].set_ylabel("Depth (px)")

        env = np.abs(rf)
        env_db = 20.0 * np.log10(env / max(float(env.max()), 1e-12) + 1e-4)
        axes[1].imshow(env_db.T, cmap="gray", aspect="auto", vmin=-45, vmax=0)
        axes[1].set_title("SIMULATED Neck k-Wave RF Envelope (dB)")
        axes[1].set_xlabel("Transducer Element")
        axes[1].set_ylabel("Time Step")
        fig.suptitle("SIMULATED Level-2 Neck Anatomy Wave Physics (k-wave-python CPU)")
        fig.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)

    return {
        "rf_shape": list(rf.shape),
        "rf_max_pa": float(np.max(np.abs(rf))),
        "grid_shape": [nx, ny],
        "dx_mm": dx_m * 1000.0,
        "status": "SIMULATED_KWAVE_NECK_CPU_OK",
    }
