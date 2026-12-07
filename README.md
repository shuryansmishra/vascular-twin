# Ultrasound-Guided Vascular Access Phantom with a Digital Twin

**Interactive 3D Web Portal:** https://shuryansmishra.github.io/vascular-twin/  
**Preliminary Plan PDF (Download):** https://shuryansmishra.github.io/vascular-twin/preliminary_plan_3page.pdf

Open-source computational digital twin, parametric CAD, automated design-rule checks, ultrasound/needle simulators, AI fine-tuning & RL pipelines, and wet-lab validation hooks for a low-cost vascular access training phantom (CAIR, IIT Mandi).

> [!IMPORTANT]
> **Honesty & Data Policy:** All imaging, force, and RL outputs in `reports/sim/` and `reports/e3/` are **SIMULATED**. Real public ultrasound experiments (`reports/e1/*_REAL_*.csv`) used Kaggle Tesla T4 GPU on CC BY 4.0 Mendeley Carotid and SegThy data. Zero physical wet-lab measurements exist yet (`LAB DATA NEEDED` in `lab_data/*.csv`).

## Repository Structure
- `app/dashboard.py` — 6-tab interactive Streamlit Digital Twin portal incl. 3D tissue-vessel-probe-needle viewport (`make dashboard`).
- `configs/` — `design_peripheral.yaml` (VATA 3-vein spec) and `design_neck.yaml` (SegThy 16-volunteer median anatomy).
- `src/phantom/` — `geometry.py` (CadQuery + `trimesh`), `rules.py` (automated DRC), `acoustics.py` (Level-1 B-mode + Level-2 `k-wave-python`), `needle.py` (analytic force model + `NeedleEnv`), `tissue3d.py` (coupled 3D deformation + HTML5 canvas viewport), `data_prep.py` (subject-wise splits, RLE), `metrics.py`, `segmentation.py`.
- `experiments/` — `e1_finetune.py` (ResNet-34 U-Net), `e2_domain_gap.py`, `e3_needle_rl.py` (PPO vs heuristic), `colab_e1_runner.py`, `kaggle_e1_notebook.ipynb`.
- `scripts/` — `run_cad_and_checks.py`, `run_simulations.py`, `compute_neck_params.py`, `prepare_e1_bundles.py`, `analyze_lab_data.py`, `make_manifest.py`.
- `lab_data/` & `lab_protocols/` & `recipes/` — Standardized CSV templates, analysis script, and step-by-step protocols with SDS safety notes.
- `docs/` — `preliminary_plan.md`, `detailed_work_plan.md`, `requirements.md`, `claims.md`, `licences.md`, `SETUP.md`, `COLAB.md`, `research/`.
- `paper/` — `outline.md` and Methods draft (`LAB DATA NEEDED` placeholders).

## Verified Results
- **Automated Tests & Lint (`make test`):** `ruff check` passes (`0` errors); `pytest` passes (`20+` tests, including Streamlit portal smoke tests).
- **Parametric CAD (`reports/cad/cad_summary.json`):** Both `peripheral_vata_stage1` and `neck_ijv_carotid_stage2` export watertight `tissue_block`, `mould`, and `cores` STLs (`volume_rel_error <= 0.00088`), passing `7/7` design rules in `reports/fit_report.md`.
- **Ultrasound Simulation (`reports/sim/sim_summary_SIMULATED.json`, `SIMULATED`):**
  - Speed-of-sound depth check: `11.99 mm` (`c=1540 m/s`) vs `18.48 mm` (`c=1000 m/s`) -> **`1.541x`** depth distortion; mean Level-1 CNR `5.994 dB`.
  - Level-2 `k-wave-python` CPU wave-physics (`96 x 96`, `0.3 mm` single vessel & `96 x 128`, `0.35 mm` neck IJV+Carotid+Trachea): `SIMULATED_KWAVE_CPU_OK` / `SIMULATED_KWAVE_NECK_CPU_OK`.
- **Real-Data E1 Fine-Tuning (`shuryans/phantom-vascular-e1-gpu`, Kaggle Tesla T4, 3 seeds × 3 fracs × 3 arms):**
  - **Mendeley Carotid (`n=1,100`):** `sim` reaches `0.8953` vs `0.8545` (`imagenet`) / `0.7176` (`scratch`) at `10%` labels, and `0.9446` (`0.682 mm` HD95) at `100%` (`reports/e1/e1_summary_REAL_MENDELEY.csv`).
  - **SegThy Neck US (`n=930`):** `sim` reaches `0.8316` vs `0.7112` (`imagenet`) / `0.3599` (`scratch`) at `10%` labels, and `0.8661` at `100%` (`reports/e1/e1_summary_REAL_SEGTHY.csv`).
- **In-Silico RL (`reports/e3/e3_results_SIMULATED.csv`, `SIMULATED`, 250k steps × 3 seeds × 300 episodes):**
  - Closed-loop heuristic leads at low/moderate noise (`0.998 ± 0.004` vein hit at `0.5 mm`, `0.927 ± 0.012` at `2.0 mm`), while PPO matches vein hit at `3.0 mm` (`0.833 ± 0.062` vs `0.832 ± 0.053`) with fewer artery hits (`0.032` vs `0.050`).

## Quickstart (Local CPU)
```zsh
make setup      # Creates .venv (Python 3.11) and installs pinned dependencies
make test       # Runs ruff lint + pytest suite
make check      # Exports watertight CAD STLs + reports/fit_report.md
make sim        # Runs Level-1 B-mode, 1.54x SoS check, needle trace, Level-2 k-Wave CPU
make e1         # Runs E1 U-Net smoke test on synthetic data
make e3         # Runs E3 in-silico PPO vs heuristic needle-steering RL (SIMULATED)
make report     # Analyzes lab_data/*.csv templates + updates data/manifest.json
make dashboard  # Launches interactive Streamlit digital-twin portal (localhost:8501)
```

## Datasets & GPU Execution Notes
- `data/raw/` holds verified local copies of **SegThy (D1)**, **Mendeley Carotid (D2)**, and **Kaggle Nerve (D3)** (`data/manifest.json`, gitignored); `data/processed/` holds compressed `uint8` `.npz` bundles.
- See `docs/COLAB.md` for both Colab CLI chunked upload and Kaggle GPU (`experiments/kaggle_e1_notebook.ipynb`) workflows.

## Licences & Limitations
- See `docs/licences.md`: `k-wave-python` is **GPL-3.0** (used strictly as a pip dependency, never vendored); choose MIT/Apache-2.0 or GPL-3.0 `LICENSE` with your supervisor before publishing externally.
- Physical phantom builds, acoustic/mechanical coupon measurements, real phantom US scans (`e2_domain_gap`), and ethics-approved expert usability ratings remain **LAB DATA NEEDED**.
