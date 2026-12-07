#!/usr/bin/env python3
"""Single-command Colab T4 / Kaggle GPU runner for full Experiment E1 + E2 on real .npz bundles."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def _unpack_chunks(root: Path) -> None:
    for prefix in ("colab_pkg.tar.gz", "kaggle_pkg.tar.gz"):
        parts = sorted(root.glob(f"{prefix}.part_*"))
        if not parts:
            continue
        tmp_tar = root / f"_{prefix}"
        print(f"[UNPACK] Combining {len(parts)} parts into {tmp_tar.name} ...", flush=True)
        with tmp_tar.open("wb") as dst:
            for part in parts:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, dst)
        with tarfile.open(tmp_tar, "r:gz") as tf:
            tf.extractall(root)
        tmp_tar.unlink(missing_ok=True)
        print(f"[UNPACK] Extracted {prefix} into {root}", flush=True)


def run(cmd: list[str], env: dict[str, str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    py = sys.executable
    if "__file__" in globals():
        root = Path(__file__).resolve().parents[1]
    elif Path("/content").exists():
        root = Path("/content")
    else:
        root = Path.cwd()
    os.chdir(root)
    _unpack_chunks(root)
    env = os.environ.copy()
    src_dir = str(root / "src")
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    env.setdefault("MPLBACKEND", "Agg")
    out_dir = Path("reports/e1")
    ckpt_dir = Path("runs/checkpoints")

    jobs = [
        ("data/processed/mendeley_carotid.npz", "REAL_MENDELEY", False),
        ("data/processed/segthy_2d.npz", "REAL_SEGTHY", False),
        ("data/processed/kaggle_nerve.npz", "REAL_KAGGLE_NERVE", True),
    ]
    for npz_path, label, no_sim in jobs:
        p = Path(npz_path)
        if not p.exists():
            print(f"[SKIP] Missing {p}", flush=True)
            continue
        cmd = [
            py,
            "experiments/e1_finetune.py",
            "--data-mode",
            "npz",
            "--data-dir",
            str(p),
            "--domain-label",
            label,
            "--view",
            "short",
            "--epochs-real",
            "10",
            "--epochs-sim",
            "5",
            "--n-sim",
            "2000",
            "--seeds",
            "0",
            "1",
            "2",
            "--fracs",
            "0.1",
            "0.25",
            "1.0",
            "--out-dir",
            str(out_dir),
            "--save-ckpt-dir",
            str(ckpt_dir),
        ]
        if no_sim:
            cmd.append("--no-sim-arm")
        run(cmd, env)

    # Evaluate E2 domain gap on trained sim-pretrained Mendeley & SegThy checkpoints
    for label in ("REAL_MENDELEY", "REAL_SEGTHY"):
        ckpt = ckpt_dir / f"e1_{label}_sim_seed0.pt"
        if ckpt.exists():
            run(
                [
                    py,
                    "experiments/e2_domain_gap.py",
                    "--checkpoint",
                    str(ckpt),
                    "--out-csv",
                    f"reports/e2_domain_gap_{label}.csv",
                ],
                env,
            )


if __name__ == "__main__":
    main()
