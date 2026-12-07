# Preliminary Plan: Ultrasound-Guided Vascular Access Phantom with a Digital Twin

**Prepared for:** CAIR, IIT Mandi  
**Status:** Preliminary plan and methodology (`PLAN` + `SIMULATED` digital twin; zero wet-lab measurements collected yet — marked `LAB DATA NEEDED`).  
**Last Updated:** 2026-12-07

---

## 0. Review of Three Reference Commercial Phantoms

Facts below are taken directly from the three manufacturer/distributor product pages reviewed (not independently tested in the lab).

| Attribute | POCL India / CIRS Model 072 | VATA Inc. 3-Vein Bifurcated (SKU 705/706) | Blue Phantom BPIJ500 (GT Simulators) |
|---|---|---|---|
| **Clinical Use** | Ultrasound-guided injection & venipuncture | Peripheral vascular access training | Internal jugular central line placement (needle, guidewire, dilation, catheter) |
| **Tissue Material** | Durable elastomeric compound; linked CIRS page sits under "Zerdine hydrogel" | Undisclosed; marketed as durable, reusable, tissue-like feel | "SimulexUS" self-healing tissue (**marked patented**; transparent) |
| **Vessels & Geometry** | Vessels accessible from top & bottom; syringe refill | 5 mm vein @ 7.5 mm depth; 7 mm vein @ ~12 mm bifurcating into two 5 mm veins; 9 mm vein @ 15 mm depth (depth to top of vein) | Internal jugular vein & carotid artery, plus trachea & clavicle |
| **Realism Features** | Realistic acoustics; does not dry out; no special handling | Curved patient-like surface; two skin tones | Compressible vein; hand-bulb arterial pulsation; red/blue fluid feedback; QuickFill ports; external landmarks |
| **Dimensions / Weight** | Not listed on page | $17.8 \times 10.2 \times 3.2$ cm, 439 g | $25 \times 28 \times 13$ cm, 2.8 kg |
| **Stated Needle Limits** | Not stated on page | Not stated on page | 18–21 G sharp, unbent needles only; proprietary refill fluid |
| **Listed Price** | Quote on request | US\$484 | US\$2,853.08 |

**Key Takeaways:** (1) VATA gives concrete peripheral vessel diameters/depths (`REQ-01`); (2) BPIJ500 highlights the need for an adjacent compressible vein vs pulsatile artery pair and landmarks (`REQ-03`); (3) proprietary formulas must NOT be copied — we build strictly from open peer-reviewed literature; (4) commercial models lack open CAD files, published characterization data, and predictive digital-twin software.

---

## 1. Materials

### 1.1 Tissue-Mimicking Bulk Material (TMM)
| Candidate | Rationale & Open Source | Key Risks / Notes |
|---|---|---|
| **Polyvinyl Alcohol Cryogel (PVA-c)** *(Stage 1–2 primary)* | Mechanical modulus and acoustic impedance tuned via freeze-thaw cycles (Nisar et al., 2020, `PMC7419379`). Tough, self-supporting around lumens. | Requires controlled freeze-thaw cycling; heat-sensitive (pull out cores mechanically, do not melt). Verify exact wt% from full PDF before casting. |
| **Guar-Borax Self-Healing Gel** *(SonoGuar-type, primary low-cost option)* | Guar gum, borax, glycerol, oil, and water (Bikkani et al., 2026, `WestJEM` 27(3):735–744): reported ~US\$3/kg, self-healing tracks (~30 min viscoelastic recovery, ~5 h track healing). | New recipe; verify exact weight ratios from full text, monitor dehydration, handle borax per SDS. |
| **Agar / Gelatin** | Low-cost, quick setup, reasonable acoustic match. | Poor puncture durability; dries out and degrades rapidly. Coupon baseline only. |
| **Silicone (Ecoflex / PDMS)** | Durable and easy to cast. | Speed of sound $\sim 1000$ m/s vs $1540$ m/s tissue (causes $1.54\times$ depth distortion). **Use ONLY for thin skin sheet (1–1.5 mm) or vessel walls**, never as bulk TMM. |

### 1.2 Acoustic Scatterers & Vessel-Mimicking Materials
- **Scatterers:** Graphite, talcum powder, or cellulose micro-particles (sub-wavelength). Nisar et al. (2020) used ~2.5% scattering agent in vessel layers and ~0.05% in tissue background; final concentrations must be tuned via coupon measurements (`LAB DATA NEEDED`).
- **Vessels:** Stage 1 uses silicone or C-Flex tubing (`5, 7, 9` mm) connected to luer ports; Stage 2 upgrades to lost-core (pull-out PLA/PTFE cores) wall-less lumens or cast PVA-c walled vessels. Optional future stretch: photo-curable BEMA hydrogel (Zheng et al., 2026, *Ultrasonics*).
- **Auxiliary:** Water-glycerol blood-mimicking or coloured fluid; PLA/PETG printed rigid neck landmarks (trachea, clavicle); pigmented silicone skin layer.

---

## 2. Fabrication Methodology

| Method | Role in Build | Advantages | Watch-Outs |
|---|---|---|---|
| **3D-Printed Moulds (PLA/PETG)** | Open-top block cavity, end-wall port holes, skin frame, landmarks | Fast parametric iteration directly from `configs/*.yaml` | Seal layer lines and apply mould release |
| **Tube Insertion (Stage 1)** | Straight & bifurcated peripheral vessels | Leak-proof, rapid assembly | Visible artificial tube wall |
| **Pull-Out / Lost Cores (Stage 2)** | Wall-less neck vein & artery lumens | Realistic lumen boundary, soft collapse | Requires axial pull clearance and smooth surface finish |
| **Layered Casting & Degassing** | Tissue bulk + thin silicone skin | Tunable acoustic/mechanical layers | Degas thoroughly (vacuum chamber or slow stir + rest) to avoid air-bubble artefacts |

---

## 3. Experimental Procedure (Step by Step)

1. **Confirm requirements** (`docs/requirements.md`) with supervisor.
2. **Generate parametric CAD & run fit checks:** Run `make check` (`src/phantom/geometry.py` + `src/phantom/rules.py`) to verify margins ($\ge 3$ mm), needle ratio ($\le D/3$), attenuation loss ($< 60$ dB), probe footprint ($40 \times 10$ mm), and air-bleed slope before printing.
3. **Simulate B-mode appearance (`SIMULATED`):** Run `make sim` to predict vessel depth, contrast, and speed-of-sound behaviour.
4. **Print moulds, cores, and landmarks** from `reports/cad/*.stl`; test dry fit of pull-out cores.
5. **Cast $3 \times 3 \times 3$ cm material coupons** changing one variable at a time (scatterer %, freeze-thaw cycles); log every batch in `recipes/recipes.csv`.
6. **Characterise coupons** (Protocol 02–03) and select the recipe closest to $c \approx 1540$ m/s and $\alpha \approx 0.5$ dB/cm/MHz (`LAB DATA NEEDED`).
7. **Prepare degassed tissue mixture**, fix tubes/cores in tension inside the sealed mould, cast tissue block, cure or run freeze-thaw cycles.
8. **Extract cores**, attach luer ports, flush lumens with coloured fluid, bleed trapped air from elevated port, and inspect for leaks.
9. **Add thin silicone skin & landmarks**, connect syringe/bulb (or peristaltic pump for arterial pulsation).
10. **Scan phantom on linear ultrasound probe**, record measurements in `lab_data/imaging_validation.csv`, and compare directly against digital-twin predictions.

*Safety:* Follow chemical SDS (borax, hot PVA, fine scatterer powders), wear PPE, use sharps containers for 18–21 G needles, and never apply to humans or clinical care.

---

## 4. Testing and Validation Plan

| Dimension | Protocol & Instrument | Proposed Target | Current Status |
|---|---|---|---|
| **Acoustics** | Pulse-echo or scanner reflector substitution (`lab_data/acoustic_coupons.csv`) | $c = 1540 \pm 15$ m/s, $\alpha = 0.5 \pm 0.05$ dB/cm/MHz (IEC 61685 literature target) | **LAB DATA NEEDED** |
| **Geometry** | Ultrasound/CT measured diameter & depth vs CAD (`lab_data/imaging_validation.csv`) | Absolute error $< 0.5$ mm (proposed) | **LAB DATA NEEDED** |
| **Mechanics** | Compression/indentation (`ASMI`-style or UTM + Shore durometer, `lab_data/mechanical_coupons.csv`) | Soft-tissue kPa modulus; vein collapses under light probe load | **LAB DATA NEEDED** |
| **Puncture Feel** | Axial force-depth trace with 18–21 G needle (`lab_data/needle_force_traces.csv`) | Distinct skin/wall puncture peaks + realistic shaft friction | **LAB DATA NEEDED** |
| **Imaging Quality** | Vessel CNR & needle tip visibility at $30^\circ$–$45^\circ$ | Positive CNR, clear lumen and needle shaft | `SIMULATED` baseline ready; **LAB DATA NEEDED** |
| **Durability** | Repeated punctures (10–100+), leak & weekly weight checks (`lab_data/durability_log.csv`) | Zero leaks, minimal dehydration, minimal permanent tracks | **LAB DATA NEEDED** |
| **Usability & Ethics** | Expert face validity (1–5 Likert) + SUS + optional trainee trial (`Protocol 06`) | Median rating $\ge 4/5$ (only after IEC/IRB ethics approval & consent) | **PENDING ETHICS APPROVAL** |

---

## 5. Resources

- **Equipment:** FDM 3D printer, vacuum chamber/pump (or slow-stir degassing fallback), freezer with temperature logger (for PVA-c), magnetic hot-plate stirrer, analytical/kitchen scale, low-range load cell + linear stage (or `ASMI` / tabletop tester), Shore 00/000 durometer, clinical ultrasound scanner with 7–15 MHz linear probe (or open pulse-echo `echomods`/`Murgen` kit for coupons only), optional peristaltic pump + Arduino/ESP32.
- **Consumables:** PVA powder, guar gum, borax, glycerol, agar/gelatin, Ecoflex/PDMS silicone + pigments, talc/graphite/cellulose scatterers, silicone/C-Flex tubing, luer fittings, 18–21 G needles, PLA/PETG filament, mould release.
- **Software (Installed Locally in `.venv`):** Python 3.11, `CadQuery`, `trimesh`, `PyVista`, `NumPy`, `SciPy`, `pandas`, `matplotlib`, `nibabel`, `SimpleITK`, `OpenCV`, `k-wave-python` (GPL-3.0 dependency), `PyTorch`, `segmentation_models_pytorch`, `MONAI`, `Gymnasium`, `Stable-Baselines3`, `pytest`, `ruff`, `Git` (local). Future lab hooks: 3D Slicer + `SlicerIGT` + `PLUS` + `SOFA`.

---

## 6. Innovation and Simulation Section (Digital Twin)

Unlike commercial models, this project introduces a **software-first digital twin**:
1. **Parametric CAD + Automated Design-Rule Checks (`src/phantom/geometry.py`, `src/phantom/rules.py`):** Generates watertight STLs directly from `configs/design_peripheral.yaml` and `configs/design_neck.yaml` and automatically audits margins, needle ratios, attenuation budget, probe footprint, demouldability, and air-bleeding (`reports/fit_report.md`).
2. **Dual-Level Ultrasound Simulator (`src/phantom/acoustics.py`):**
   - *Level 1 (CPU, <1 s):* Attenuation, smoothed Rayleigh speckle, anechoic lumens, bright vessel walls, TGC, and exact speed-of-sound depth distortion ($\text{displayed depth} = \text{true depth} \times 1540 / c$). Verified to show $1.54\times$ apparent depth shift for silicone ($c=1000$ m/s).
   - *Level 2 (`k-wave-python` CPU):* Full k-space wave-physics RF pulse-echo verification on the same acoustic map.
3. **Analytic Needle Mechanics & In-Silico RL (`src/phantom/needle.py`, `experiments/e3_needle_rl.py`):** Domain-randomized puncture force traces and a `SIMULATED` Gymnasium PPO vs heuristic benchmark under perception noise.
4. **Data-Efficient Segmentation Pretraining (`experiments/e1_finetune.py`, `experiments/e2_domain_gap.py`):** Tests whether pretraining ResNet-34 U-Net on `SIMULATED` digital-twin scans improves segmentation when real labelled ultrasound data (Mendeley carotid / SegThy) is scarce (`10%`, `25%`).
5. **Future Sensing Upgrades (Stage 3 Proposals):** Electrical impedance tip-entry sensing (cf. AURA-CVC literature), low-cost camera/IMU needle tracking, and pump-driven arterial pulsation pressure feedback.

---

## References (Access Date: 2026-12-07)
1. Nisar H. et al. (2020), *Int J CARS*, `PMC7419379`, DOI `10.1007/s11548-020-02201-3`.
2. Bikkani A. et al. (2026), *SonoGuar*, *WestJEM* 27(3):735–744, DOI `10.5811/westjem.48400`.
3. Zheng et al. (2026), *Ultrasonics* 167:108144, DOI `10.1016/j.ultras.2026.108144`.
4. Bartha L. et al. (2013), *Int J CARS* 8(6):1043–1051 (PLUS surface-mesh simulator).
5. Krönke M. et al. (2022), *PLOS ONE* 17(7):e0268550 (`SegThy`, CC BY 4.0).
6. Raina et al. (2025), *AURA-CVC*, `arXiv:2507.05979`; Tyagi et al. (2024), *Regional-US*, `arXiv:2308.03717`.
7. Commercial reference pages: POCL India Model 072, VATA Inc. SKU 705/706, Blue Phantom BPIJ500 (GT Simulators).
