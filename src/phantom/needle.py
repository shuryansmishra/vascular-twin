"""Analytic needle-tissue force model, vein collapse, and Gymnasium NeedleEnv (SIMULATED only)."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces


def simulate_force_trace(
    rng: np.random.Generator,
    needle_od_mm: float = 1.27,
    max_depth_mm: float = 22.0,
    step_mm: float = 0.25,
) -> dict[str, np.ndarray | float]:
    """Generate a domain-randomized SIMULATED needle puncture force-depth curve (N vs mm)."""
    depths = np.arange(0.0, max_depth_mm + 1e-6, step_mm, dtype=np.float32)
    skin_thick = float(rng.uniform(0.8, 1.8))
    vein_top = float(rng.uniform(7.5, 14.0))
    e_skin = float(rng.uniform(80.0, 180.0))  # kPa proxy
    e_tissue = float(rng.uniform(15.0, 45.0))  # kPa proxy

    f_skin_peak = 0.012 * e_skin * needle_od_mm
    f_wall_peak = 0.010 * e_tissue * needle_od_mm
    forces = np.zeros_like(depths)

    for idx, d in enumerate(depths):
        if d < skin_thick:
            forces[idx] = f_skin_peak * (d / skin_thick) ** 2
        elif d < vein_top:
            # Post-skin relaxation + rising wall indentation near vein_top
            friction = 0.04 * (d - skin_thick)
            if d > vein_top - 2.0:
                u = (d - (vein_top - 2.0)) / 2.0
                forces[idx] = friction + f_wall_peak * (u**2)
            else:
                forces[idx] = 0.35 * f_skin_peak + friction
        else:
            # Post-puncture drop inside lumen + shaft friction
            forces[idx] = 0.20 * f_skin_peak + 0.03 * d

    forces += rng.normal(0.0, 0.05, size=forces.shape).astype(np.float32)
    return {
        "depth_mm": depths,
        "force_N": np.clip(forces, 0.0, None),
        "skin_thickness_mm": skin_thick,
        "vein_top_mm": vein_top,
    }


def vein_compressed_area_ratio(probe_pressure_kpa: float, wall_stiffness_kpa: float = 25.0) -> float:
    """Simple analytic model of venous cross-section collapse under probe compression."""
    return float(1.0 / (1.0 + max(probe_pressure_kpa, 0.0) / max(wall_stiffness_kpa, 1e-3)))


class NeedleEnv(gym.Env):
    """In-silico 2D short-axis needle-steering environment (SIMULATED only)."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}

    def __init__(self, noise: float | tuple[float, float] = 1.0, max_steps: int = 90, seed: int | None = None):
        super().__init__()
        self.noise = noise
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Discrete(5)  # 0: ex-1, 1: ex+1, 2: ang-3deg, 3: ang+3deg, 4: advance 1mm
        self.observation_space = spaces.Box(-1.0, 1.0, (7,), np.float32)
        self.cur_noise = 1.0
        self.vr = self.vx = self.vy = 0.0
        self.ar = self.ax = self.ay = 0.0
        self.bias = self.ex = self.ang = self.s = self.tx = self.ty = self.prev = 0.0
        self.t = 0

    def _obs(self) -> np.ndarray:
        n = self.cur_noise
        e = lambda: float(self.rng.normal(0.0, n))
        dx = self.vx - self.tx + e()
        dy = self.vy - self.ty + e()
        r = self.vr + 0.3 * e()
        vec = np.array(
            [dx / 20.0, dy / 20.0, r / 5.0, self.ang / 1.05, self.s / 40.0, self.ex / 20.0, float(self.s > 0)],
            dtype=np.float32,
        )
        return np.clip(vec, -1.0, 1.0)

    def _dist(self) -> tuple[float, float]:
        dv = float(np.hypot(self.vx - self.tx, self.vy - self.ty))
        da = float(np.hypot(self.ax - self.tx, self.ay - self.ty))
        return dv, da

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r = self.rng
        self.cur_noise = float(r.uniform(*self.noise)) if isinstance(self.noise, tuple) else float(self.noise)
        self.vr = float(r.uniform(2.5, 4.5))
        self.vx = float(r.uniform(-8.0, 8.0))
        self.vy = float(r.uniform(7.5, 15.0) + self.vr)
        self.ar = float(r.uniform(2.0, 3.5))
        self.ax = float(self.vx + r.uniform(-4.0, 4.0))
        self.ay = float(self.vy + self.vr + self.ar + r.uniform(-2.5, 0.5))
        self.bias = float(r.normal(0.0, 0.015))
        self.ex = self.ang = self.s = self.tx = self.ty = 0.0
        self.t = 0
        self.prev = self._dist()[0]
        return self._obs(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        rew = -0.01
        inserted = self.s > 0.0
        a = int(action)
        if a == 0 and not inserted:
            self.ex = max(-20.0, self.ex - 1.0)
            self.tx = self.ex
        elif a == 1 and not inserted:
            self.ex = min(20.0, self.ex + 1.0)
            self.tx = self.ex
        elif a in (0, 1):
            rew -= 0.2
        elif a == 2:
            self.ang = max(-1.05, self.ang - float(np.deg2rad(3.0)))
            if inserted:
                rew -= 0.1
        elif a == 3:
            self.ang = min(1.05, self.ang + float(np.deg2rad(3.0)))
            if inserted:
                rew -= 0.1
        elif a == 4:
            d = self.ang + self.bias * self.s
            self.tx += float(np.sin(d))
            self.ty += float(np.cos(d))
            self.s += 1.0

        self.t += 1
        dv, da = self._dist()
        rew += (self.prev - dv) / 30.0
        self.prev = dv
        done = False
        info: dict[str, Any] = {}
        if da < self.ar:
            rew -= 8.0
            done = True
            info["event"] = "artery"
        elif dv < self.vr - 0.5:
            rew += 10.0
            done = True
            info["event"] = "vein"
        elif self.ty > 35.0 or abs(self.tx) > 30.0:
            rew -= 3.0
            done = True
            info["event"] = "out"
        truncated = (self.t >= self.max_steps) and not done
        return self._obs(), float(rew), done, truncated, info


def heuristic_controller(obs: np.ndarray) -> int:
    """Closed-loop baseline controller: align surface entry above vein, then advance and correct."""
    dx = float(obs[0]) * 20.0
    if obs[6] == 0.0:
        return 1 if dx > 0.6 else (0 if dx < -0.6 else 4)
    return 3 if dx > 1.5 else (2 if dx < -1.5 else 4)
