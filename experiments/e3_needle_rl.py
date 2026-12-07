#!/usr/bin/env python3
"""Experiment E3: In-silico needle-steering RL (PPO vs heuristic baseline, SIMULATED only).

Runs 3 seeds by default with domain randomization over perception noise and outputs
mean + 95% confidence intervals to reports/e3/e3_results_SIMULATED.csv and figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from phantom.needle import NeedleEnv, heuristic_controller


def evaluate_policy(policy_fn, noise_mm: float, n_episodes: int = 300, seed: int = 123) -> dict[str, float]:
    env = NeedleEnv(noise=noise_mm, seed=seed)
    counts = {"vein": 0, "artery": 0, "out": 0, "timeout": 0}
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = trunc = False
        info = {}
        while not (done or trunc):
            obs, _, done, trunc, info = env.step(policy_fn(obs))
        ev = info.get("event", "timeout") if done else "timeout"
        counts[ev] += 1
    return {k: v / float(n_episodes) for k, v in counts.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=250_000)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--noises", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--out-dir", type=Path, default=Path("reports/e3"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = []

    for seed in args.seeds:
        venv = make_vec_env(lambda s=seed: NeedleEnv(noise=(0.3, 3.5), seed=s), n_envs=8, seed=seed)
        ppo = PPO("MlpPolicy", venv, seed=seed, n_steps=512, batch_size=256, ent_coef=0.01, verbose=0)
        ppo.learn(total_timesteps=args.timesteps)
        ppo_fn = lambda o, m=ppo: int(m.predict(o, deterministic=True)[0])

        for nz in args.noises:
            for name, fn in (("heuristic", heuristic_controller), ("PPO", ppo_fn)):
                res = evaluate_policy(fn, noise_mm=nz, n_episodes=args.episodes, seed=100 + seed)
                raw_rows.append({"domain": "SIMULATED", "seed": seed, "noise_mm": nz, "policy": name, **res})
        venv.close()

    df = pd.DataFrame(raw_rows)
    raw_csv = args.out_dir / "e3_raw_seeds_SIMULATED.csv"
    df.to_csv(raw_csv, index=False)

    # Aggregate mean, SD, and 95% CI across seeds (t_0.975,df=2 = 4.303 for n=3, else 1.96)
    n_seeds = max(1, len(args.seeds))
    t_crit = 4.3027 if n_seeds == 3 else 1.96
    summary = (
        df.groupby(["noise_mm", "policy"])[["vein", "artery", "out", "timeout"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["_".join(c).strip("_") for c in summary.columns.to_flat_index()]
    for metric in ("vein", "artery"):
        summary[f"{metric}_ci95"] = t_crit * summary[f"{metric}_std"].fillna(0.0) / np.sqrt(n_seeds)

    sum_csv = args.out_dir / "e3_results_SIMULATED.csv"
    summary.to_csv(sum_csv, index=False)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for pol, color in (("heuristic", "tab:blue"), ("PPO", "tab:orange")):
        sub = summary[summary["policy"] == pol].sort_values("noise_mm")
        ax.errorbar(
            sub["noise_mm"],
            sub["vein_mean"],
            yerr=sub["vein_ci95"],
            color=color,
            marker="o",
            capsize=4,
            label=f"{pol} vein hit (95% CI)",
        )
        ax.errorbar(
            sub["noise_mm"],
            sub["artery_mean"],
            yerr=sub["artery_ci95"],
            color=color,
            linestyle="--",
            marker="x",
            capsize=4,
            label=f"{pol} artery hit (95% CI)",
        )
    ax.set_xlabel("Perception Noise (mm)")
    ax.set_ylabel(f"Outcome Rate ({args.episodes} eps x {n_seeds} seeds)")
    ax.set_title("E3 SIMULATED In-Silico Needle Steering: PPO vs Heuristic Controller")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = args.out_dir / "e3_rl_vs_heuristic_SIMULATED.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(summary.round(3).to_string(index=False))
    print(f"Saved {sum_csv} and {fig_path}")


if __name__ == "__main__":
    main()
