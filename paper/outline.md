# Research Paper Outline & Methods Draft

**Working Title:** *An Open-Source Ultrasound-Guided Vascular Access Phantom with a Calibrated Digital Twin: Design Rules, Physical Validation, and Data-Efficient Vessel Segmentation*

## 1. Paper Outline
1. **Abstract:** Clinical/robotic training gap; open low-cost phantom + digital twin; three key quantitative results (`LAB DATA NEEDED` + E1/E3); key limitations.
2. **Introduction:** Cost and opacity of commercial phantoms (VATA US\$484, Blue Phantom US\$2,853); lack of CAD/simulation/measurement datasets; contributions (open parametric CAD + DRC, dual-level simulator, physical characterization, E1/E3 studies).
3. **Related Work:** PVA-c vascular phantoms (Nisar 2020), self-healing hydrogels (Bikkani 2026), 3D-printable vessels (Zheng 2026), open ultrasound simulators (Bartha 2013 / PLUS, k-Wave), SegThy & carotid segmentation (Krönke 2022, Munsterman 2024), robotic CVC (`AURA-CVC`, `Regional-US`).
4. **Methods:** *(Drafted below)*
5. **Results:**
   - Table 1: Coupon acoustic & mechanical properties by recipe (`LAB DATA NEEDED`)
   - Figure 1: Parametric CAD renders (`reports/cad/*.stl`), B-mode `SIMULATED` predictions, and `REAL` phantom scans (`LAB DATA NEEDED`)
   - Table 2: Geometry & simulator prediction error (`|measured - CAD|`, CNR) (`LAB DATA NEEDED`)
   - Table 3 & Figure 2: E1 U-Net fine-tuning Dice (`mean ± SD`, 3 seeds) on real Mendeley Carotid (`0.8953` vs `0.8545` at 10%, `0.9446` at 100%) and SegThy (`0.8316` vs `0.7112` at 10%, `0.8661` at 100%) (`reports/e1/e1_summary_REAL_*.csv`, `e1_finetune_REAL_*.png`)
   - Table 4 & Figure 3: E3 in-silico PPO vs heuristic needle-steering under perception noise (`SIMULATED`, 3 seeds, 95% CI)
   - Table 5: Durability & optional ethics-approved expert ratings (`LAB DATA NEEDED`)
6. **Discussion, Limitations, Ethics, Data & Code Availability.**

---

## 2. Methods Draft (With Explicit `LAB DATA NEEDED` Placeholders)

### 2.1 Requirements, Anatomical Targets, and Parametric CAD
Peripheral vessel targets (`5, 7, 9` mm diameter at `7.5–15` mm depth to vessel top, including a `7 -> 2 x 5` mm bifurcation) were derived from commercial peripheral benchmarks (`configs/design_peripheral.yaml`). Neck targets (internal jugular vein and common carotid artery) were extracted directly from the CC BY 4.0 SegThy 3D ultrasound ground-truth masks across 16 volunteers (32 volumes, 12,509 transverse vessel slices, `scripts/compute_neck_params.py`), yielding median diameters of `6.705 mm` (carotid, 5th–95th: `5.145–7.970 mm`) and `5.946 mm` (internal jugular, `2.551–11.437 mm` reflecting probe compression), median depths of `12.24 mm` / `11.40 mm`, and median centroid separation of `9.14 mm` (`configs/design_neck.yaml`). Parametric tissue blocks, open-top two-part split casting moulds with alignment pins, rigid neck landmarks, and axial pull-out cores were generated in Python using CadQuery and exported to STL, with watertightness and volume consistency ($\le 1\%$ relative discrepancy) verified via `trimesh`.

### 2.2 Automated Design-Rule Checks
Prior to fabrication, every configuration is audited against seven configurable engineering rules (`src/phantom/rules.py`): housing and 3D-printer bed fit, $\ge 3.0$ mm tissue margin, needle OD $\le D/3$ for 18–21 G needles, round-trip attenuation budget ($\alpha \cdot f \cdot 2 \cdot d_{\text{cm}} \le 60$ dB), $40 \times 10$ mm flat probe footprint, undercut-free axial core extraction, and elevated air-bleed slope.

### 2.3 Dual-Level Ultrasound Simulation (`SIMULATED`)
Level-1 B-mode synthesis (`src/phantom/acoustics.py`) models depth-cumulative attenuation, smoothed Rayleigh speckle, echogenic vessel walls, anechoic lumens, time-gain compensation (TGC), and speed-of-sound depth scaling ($\text{displayed depth} = \text{true depth} \times 1540 / c$). Level-2 wave-physics verification employs `k-wave-python` (`kspaceFirstOrder2D`, GPL-3.0 runtime dependency) on the same acoustic property grid.

### 2.4 Phantom Fabrication & Physical Characterization (`LAB DATA NEEDED`)
- **Materials & Casting:** `[LAB DATA NEEDED: final selected PVA-c wt% / freeze-thaw cycle count or SonoGuar guar-borax mass ratios, scatterer wt%, degassing vacuum pressure, and cure duration]`.
- **Acoustic Testing:** `[LAB DATA NEEDED: pulse-echo / scanner speed of sound (m/s) and attenuation (dB/cm/MHz) across n >= 3 coupons per recipe]`.
- **Mechanical & Needle Puncture Testing:** `[LAB DATA NEEDED: compression/indentation modulus (kPa), Shore durometer, and axial needle force-depth curves across 18–21 G]`.
- **Durability & Imaging Validation:** `[LAB DATA NEEDED: ultrasound scanner/probe model, frequency, measured diameter/depth vs CAD, CNR, puncture count without leak, and weekly mass loss]`.

### 2.5 Vessel Segmentation Fine-Tuning (E1 & E2) and In-Silico Needle RL (E3)
E1 evaluates a ResNet-34 U-Net (`segmentation_models_pytorch`) across `scratch`, `imagenet`, and `sim` (pretrained on 2,000 `SIMULATED` B-mode images) arms at `10%`, `25%`, and `100%` of subject-split real training data over 3 seeds. E3 evaluates a `stable_baselines3` PPO agent against a closed-loop heuristic controller inside a 2D `NeedleEnv` (`gymnasium.Env`) with unknown tissue-deflection bias and perception noise (`0.5–3.0` mm) over 3 seeds; E3 is strictly in silico.
