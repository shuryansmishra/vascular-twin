# Research Summary: Verification, Stack Decisions & Risks

**Date:** 2026-12-07

## 1. Verified vs. Unverified Summary
- **VERIFIED:**
  - Commercial product specifications from the user-provided reference pages (POCL Model 072, VATA 3-vein bifurcated SKU 705/706, Blue Phantom BPIJ500 — manufacturer claims, not independently lab-tested).
  - Core literature: Nisar et al. (2020) PVA-c walled phantom, Bikkani et al. (2026) SonoGuar self-healing hydrogel, Zheng et al. (2026) BEMA hydrogel, Bartha et al. (2013) PLUS mesh simulator, KBVTrainer, AURA-CVC (`2507.05979`), Tyagi et al. (`2308.03717`), Krönke et al. (2022) SegThy, Alsharid et al. (2025) SonoDQS.
  - Core software licences: `CadQuery` (Apache-2.0), `trimesh`/`PyVista`/`smp`/`Gymnasium`/`SB3` (MIT), `MONAI` (Apache-2.0), `k-wave-python` (GPL-3.0), `PlusLib`/`SlicerIGT` (BSD-3-Clause), `SOFA` (LGPL-2.1 core / GPL-2+ apps).
  - Dataset licences & identities: `SegThy` (`MedOtter/SegThy`, CC BY 4.0), Mendeley Carotid (`10.17632/d4xt63mgjm.1`, CC BY 4.0), `kidneyUS` (CC BY-NC-SA 4.0).
- **PARTLY VERIFIED / UNVERIFIED:**
  - Full-text IEC 61685 PDF (paywalled; $1540 \pm 15$ m/s and $0.5 \pm 0.05$ dB/cm/MHz used as literature-quoted targets).
  - Exact PVA-c wt% / freeze-thaw cycle table in Nisar (2020) and exact guar/borax gram ratios in Bikkani (2026) — must be read from full-text PDFs before wet-lab casting.
  - Munsterman et al. (2024) exact Dice table — verify full PDF before citing specific numerical Dice baselines.
  - `Mus-V`, `UBPD`, and `Regional-US` direct download availability and exact licences.
  - Local runtime behaviour of `PlusLib` / `SlicerIGT` / `SOFA` (deferred until Stage 2/lab scanner integration).

## 2. Recommended Technology Stack Comparison

| Component | Recommended Choice | Alternative Considered | Why Recommended Choice Wins Here |
|---|---|---|---|
| **Parametric CAD** | **CadQuery** (Python 3.11) | FreeCAD GUI, OpenSCAD | Pure Python code parameterized directly from `configs/*.yaml`, version-controllable in Git, exports watertight STLs checked via `trimesh` in CI/pytest. |
| **Ultrasound Sim** | **Level-1 analytic B-mode** + **Level-2 `k-wave-python`** | Field II (MATLAB), PLUS surface-mesh | Level-1 runs in <1 s on CPU for 2,000+ AI training images & `1.54x` speed-of-sound verification; `k-wave-python` adds full wave-physics validation without needing MATLAB. |
| **Mechanics & RL** | **Analytic force model + Gymnasium/PPO** | SOFA FEM (Stage 2+) | Runs locally on 8 GB Mac CPU in minutes with reproducible 3-seed CIs; SOFA C++ integration reserved for Stage 2 deformable FEM. |
| **Segmentation** | **PyTorch + `segmentation_models_pytorch` (ResNet-34 U-Net)** + **MONAI** | nnU-Net v2 | Lightweight, fixed hyperparameters for clean controlled ablation (`scratch` vs `imagenet` vs `sim`), runs smoothly on free Colab T4 GPU. |
| **Tissue Bulk (Stage 1)** | **PVA-c** or **SonoGuar-type guar-borax** + **silicone/C-Flex tubes** | Pure silicone bulk, agar | Silicone has $c \approx 1000$ m/s (causes $1.54\times$ depth distortion); agar dries/degrades fast. PVA-c & guar-borax match $c \approx 1540$ m/s with superior puncture durability. |

## 3. Top Project Risks & Mitigations
1. **GPL-3.0 contamination risk (`k-wave-python`):** Keep `k-wave-python` strictly as an optional pip-installed dependency behind a clean wrapper (`src/phantom/acoustics.py`); never copy its source into our repository. Agree release license (MIT/Apache vs GPL-3.0) with supervisor.
2. **Data leakage & view mismatch:** Mendeley carotid images may be long-axis whereas central-line ultrasound is primarily short-axis; SegThy left/right label IDs differ (`{2,3}` vs `{4,5}`). Enforce subject-wise splits (`subject_id`) and explicit axis/view checks in code.
3. **8 GB local RAM limit:** Keep heavy 2D U-Net fine-tuning on Colab T4 GPU and guard local scripts with lightweight CPU defaults + `--smoke-test` modes.
4. **No physical lab measurements yet:** Clearly mark all current numbers as `SIMULATED` or `PLAN`, and provide empty `LAB DATA NEEDED` templates ready for wet-lab entry.
