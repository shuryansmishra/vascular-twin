# Preliminary Plan: Open-Source Ultrasound-Guided Vascular Access Phantom with a Digital Twin

**Scope:** Preliminary plan for a two-stage vascular access phantom (Stage 1: peripheral forearm block; Stage 2: neck internal jugular vein and common carotid artery with landmarks) paired with a live 6-tab computational digital-twin portal (`app/dashboard.py`, `http://localhost:8501`).  
**Data & Honesty Statement:** CAD/DRC checks, physics/RL plots (`SIMULATED`), and public-dataset AI benchmarks (`SegThy`, `Mendeley Carotid`) reflect verified runs. Zero wet-lab phantom measurements exist yet (`LAB DATA NEEDED`).

---

## 1. Benchmark Context & Dataset-Driven Targets

Commercial phantoms define target clinical realism but remain costly and closed: **VATA 3-Vein Bifurcated (SKU 705/706)** (`17.8 × 10.2 × 3.2 cm`, `439 g`, US\$484: `5 mm @ 7.5 mm`, `7 mm @ ~12 mm -> 2 × 5 mm`, `9 mm @ 15 mm`); **Blue Phantom BPIJ500** (`25 × 28 × 13 cm`, `2.8 kg`, US\$2,853.08: compressible IJV, hand-bulb carotid, landmarks, 18–21 G needles inside patented `SimulexUS`, never copied); and **POCL / CIRS Model 072**. For Stage 2, we extracted real anatomy from CC BY 4.0 **SegThy** across **16 volunteers (32 volumes, 12,509 slices)** (`configs/design_neck.yaml`): carotid `6.705 mm` median (`5.145–7.970 mm`) at `12.24 mm`, IJV `5.946 mm` (`2.551–11.437 mm` under compression) at `11.40 mm`, spacing `9.14 mm`.

---

## 2. Materials Selection (Tissue, Vessels, Scatterers, Landmarks)

| Subsystem | Candidate Material / Literature Source | Rationale & Verified Digital-Twin Checks | Lab Verification (`LAB DATA NEEDED`) |
|---|---|---|---|
| **Primary Tissue Bulk** | **PVA Cryogel (PVA-c)** (*Nisar et al., 2020*, `PMC7419379`) | Freeze–thaw tuned modulus & `c ~ 1540 m/s`; self-supporting around wall-less lumens. | Tune wt% & freeze–thaw cycles on `3×3×3 cm` coupons (`recipes/recipes.csv`). |
| **Low-Cost Self-Healing** | **Guar–Borax–Glycerol** (*SonoGuar*, *Bikkani et al., 2026*, *WestJEM* 27(3)) | ~US\$3/kg reported; ~30 min viscoelastic recovery & ~5 h track healing. | Follow borax SDS; seal skin vs drying; test `c`, `alpha`. |
| **Scatterers & Baseline** | **Talc / Graphite / Cellulose** (*Nisar* proxy: ~0.05% bulk, ~2.5% wall); **Agar/Gelatin** baseline | Generates realistic Rayleigh speckle; agar/gelatin used strictly as fast coupon baseline. | Vacuum/slow-stir degas to remove micro-bubbles. |
| **Vessels & Skin Layer** | **Silicone / C-Flex tubes** (Stage 1); **Wall-less pull-out lumens** (Stage 2); **1–1.5 mm silicone skin** | Bulk silicone has `c ~ 1000 m/s`, verified at **`1.541x`** depth distortion (`18.48 vs 11.99 mm`); restrict silicone to thin skin/tubes. | Flush with water–glycerol mimic; Stage-2 IJV compresses `0.50x` at 25 kPa proxy (`tissue3d.py`). |
| **Rigid Landmarks** | **3D-Printed PLA / PETG** (`trachea`, `clavicle`) | High acoustic impedance (`c ~ 2100 m/s` proxy) gives acoustic shadowing & palpation cues. | Seal layer lines before casting (`design_neck.yaml`). |

---

## 3. Fabrication Methodology & Step-by-Step Procedure

1. **Parametric CAD & Fit Gate (`make check`, `7/7 PASS`):** `CadQuery` + `trimesh` export watertight Stage-1 (`178 × 102 × 32 mm`) and Stage-2 (`160 × 120 × 45 mm`) tissue blocks, two-part split moulds, landmarks, and axial pull-out cores (`volume_rel_error <= 0.088%`). Seven Design-Rule Checks enforce `<= 220 × 220 × 250 mm` FDM bed fit, `>= 3.0 mm` margins, `18–21 G` needle ratio `<= D/3`, `< 60 dB` attenuation loss, `40 × 10 mm` flat probe window, `>= 15 mm` core pull clearance, and `+0.5 mm` air-bleed slope (`reports/fit_report.md`).
2. **Procedure Steps:** (i) Verify YAML specs + `SIMULATED` B-mode/3D portal preview; (ii) FDM-print split moulds, landmarks, cores, and `3 × 3 × 3 cm` coupon trays & test dry pull-out; (iii) Cast single-variable coupons & screen acoustics/stiffness closest to `c = 1540 ± 15 m/s`, `alpha = 0.5 ± 0.05 dB/cm/MHz`; (iv) Tension tubes/cores inside sealed split mould, pour degassed PVA-c or guar–borax bulk down mould wall, run freeze–thaw or gelation cure; (v) Extract cores axially (never melt), attach luer ports, flush coloured fluid & bleed air from raised port; (vi) Bond `1–1.5 mm` pigmented silicone skin, attach bulb/peristaltic artery line, and scan on 7–15 MHz US probe. Enforce borax/hot-PVA SDS PPE & sharps containers (research only).

---

## 4. Testing, Validation & Required Resources

| Axis | Verified Digital-Twin / Public-Data Evidence (Portal Data) | Planned Physical Lab Validation (`LAB DATA NEEDED`) |
|---|---|---|
| **Acoustics & Depth** | Level-1 CNR **`5.994 dB`**, SoS check **`1.541x`** (`11.99 vs 18.48 mm`); Level-2 `k-wave-python` neck RF `[100, 728]`, max `115.9 kPa`. | Pulse-echo/scanner coupons (`n >= 3`): `c = 1540 ± 15 m/s`, `alpha = 0.5 ± 0.05 dB/cm/MHz`. |
| **3D Geometry & Probe** | Coupled 3D interaction (`tissue3d.py`): IJV collapses `0.50x` vs stiffer carotid (`0.82x` @ 25 kPa), needle clearance & axial force. | Linear US geometry error `< 0.5 mm` vs CAD STLs (`imaging_validation.csv`). |
| **Mechanics & RL (E3)** | 18G force traces; 3-seed PPO vs heuristic (`e3_results_SIMULATED.csv`, 250k steps): `0.998 ± 0.004` hit @ `0.5 mm` noise; `0.833 ± 0.062` PPO @ `3.0 mm`. | UTM/`ASMI` indentation kPa, Shore 00/000, axial 18–21 G force curves (`needle_force_traces.csv`). |
| **AI Utility (E1 & E2)** | Kaggle Tesla T4 3-seed E1 (`2,000` `SIMULATED` pretrain): **10%-label Dice** `+0.1204` on **SegThy** (`0.8316` vs `0.7112` ImageNet, `0.3599` scratch) and `+0.0408` on **Mendeley** (`0.8953` vs `0.8545`, `0.9446` / `0.682 mm` HD95 @ 100%). | Test checkpoints (`runs/checkpoints/*.pt`) on physical phantom scans (`e2_domain_gap.py`); durability 10–100+ punctures & ethics-approved expert SUS (`>= 4/5`). |

**Resources:** FDM printer (`>= 220 × 220 mm`), vacuum pump/chamber, logged freezer, hot-plate stirrer, analytical scale, load cell + linear stage (`ASMI`/UTM), Shore durometer, 7–15 MHz US scanner (or `echomods`/Murgen), PVA, guar gum, borax, glycerol, silicone, scatterers, C-Flex tubing, luer ports, 18–21 G needles; Python 3.11 (`CadQuery`, `trimesh`, `k-wave-python` GPL-3.0 dep, `PyTorch`/`smp`/`MONAI`, `Gymnasium`/`SB3`, `Streamlit`); datasets `SegThy`, `Mendeley Carotid`, `Kaggle Nerve`.

---

## 5. Portal Graphs, Figures & Data Pointers (`http://localhost:8501`)

**Code & Data Pointers:** Portal `app/dashboard.py` · 3D physics `src/phantom/tissue3d.py` · Acoustics `src/phantom/acoustics.py` · DRC `reports/fit_report.md` · Claims `docs/claims.md` · Raw CSV metrics `reports/e1/e1_summary_REAL_{MENDELEY,SEGTHY}.csv`, `reports/e3/e3_results_SIMULATED.csv`, `reports/sim/sim_summary_SIMULATED.json`.

![3D Tissue-Probe-Needle Interaction (SIMULATED)](../reports/sim/portal_3d_interaction_SIMULATED.png)
![Stage-2 Parametric CAD Preview](../reports/cad/neck_ijv_carotid_stage2_preview.png)
![Speed-of-Sound Depth Check (SIMULATED)](../reports/sim/speed_of_sound_check_SIMULATED.png)
![Level-2 k-Wave Neck Simulation (SIMULATED)](../reports/sim/level2_kwave_neck_SIMULATED.png)
![E1 Real SegThy Dice Curves](../reports/e1/e1_finetune_REAL_SEGTHY.png)
![E3 In-Silico RL vs Heuristic (SIMULATED)](../reports/e3/e3_rl_vs_heuristic_SIMULATED.png)
