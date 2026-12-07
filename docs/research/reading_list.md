# Research Reading List & Source Verification

**Verified Date:** 2026-12-07 (local workspace research log)  
**Rule:** Only facts observed in opened/queried primary records are marked `VERIFIED`. Anything not yet inspected at full-text or runtime level is marked `UNVERIFIED`.

---

## 1. Peer-Reviewed Literature & Standards

| ID | Citation | Key Findings Relevant to Project | Primary Source | Access Date | Status |
|---|---|---|---|---|---|
| R1 | Nisar H., Moore J., Piazza R., Maneas E., Chen E.C.S., Peters T.M. (2020). *A simple, realistic walled phantom for intravascular and intracardiac applications*. Int J CARS, DOI: `10.1007/s11548-020-02201-3`, PMCID: `PMC7419379`. | 10% w/w PVA resin (MW 146k–186k, 99%+ hydrolyzed) in distilled water; 2.5% w/w talc (vessel wall) & 0.05% w/w talc (tissue bulk); freeze-thaw at -20°C (6 h) to 15°C (10 h); CT geometry ~0.9 mm mean error. | PubMed Central (`PMC7419379`) | 2026-12-07 | **VERIFIED** |
| R2 | Bikkani A., Pudewa F., Gabriel B., et al. (2026). *SonoGuar: A Self-healing Hydrogel for Higher Fidelity Ultrasound-guided Procedure Training*. Western J Emerg Med, 27(3):735–744, DOI: `10.5811/westjem.48400`. | Per ~485 g unit yield: 20 g guar gum + 20 g canola oil (slurry first) + 340 g distilled water + 20 g glycerol + 4.3 g borax (0.5 tsp) in 81 g water (~$3/kg, ~10 min active); viscoelastic recovery ~30 min, tracks heal by ~5 h. | WestJEM / PMC / Ovid | 2026-12-07 | **VERIFIED** |
| R3 | Zheng et al. (2026). *Acoustic and mechanical characterisation of a 3D-printable transparent vessel-mimicking material for pre-clinical imaging*. Ultrasonics, Vol. 167, Art. 108144, DOI: `10.1016/j.ultras.2026.108144`. | BEMA photo-curable hydrogel: $c = 1608.6 \pm 8.74$ m/s, $\alpha = 0.64 \pm 0.12$ dB/cm/MHz, indentation modulus $425$ kPa (vs ~7.07 kPa ex-vivo rat aorta). Useful later stretch option, too stiff out-of-the-box without optimization. | Heriot-Watt / ScienceDirect | 2026-12-07 | **VERIFIED** |
| R4 | Bartha L., Lasso A., Pinter C., Ungi T., Kéri Z., Fichtinger G. (2013). *Open-source surface mesh-based ultrasound-guided spinal intervention simulator*. Int J CARS 8(6):1043–1051. | Open-source surface-mesh ultrasound simulator integrated into PLUS toolkit & 3D Slicer ecosystem for real-time tracked B-mode synthesis. | PubMed / Int J CARS | 2026-12-07 | **VERIFIED** |
| R5 | Ungi T. et al. — SlicerIGT & Perk Lab navigation / KBVTrainer (*Healthc Technol Lett*, `PMC6952253`). | Open-source virtual kidney biopsy trainer built on 3D Slicer, PLUS, and iMSTK. | PubMed Central / SlicerIGT | 2026-12-07 | **VERIFIED** (concept; exact build versions UNVERIFIED locally) |
| R6 | Raina et al. (2025). *AURA-CVC: Autonomous Ultrasound-guided Robotic Assistance for Central Venous Catheterization*. `arXiv:2507.05979`. | Robotic ultrasound-guided CVC tested on a commercial Blue Phantom model using RGB-D landmark detection and vessel reconstruction. Supports positioning our phantom as an open robotic testbed. | arXiv `2507.05979` | 2026-12-07 | **VERIFIED** |
| R7 | Tyagi et al. (2023/2024). *Nerve Block Target Localization and Needle Guidance for Autonomous Robotic Ultrasound Guided Regional Anesthesia*. `arXiv:2308.03717` (IROS 2024). | Introduced `Regional-US` dataset (227 brachial plexus videos, clinician nerve + needle annotations). Reference for needle tracking / segmentation ideas. | arXiv `2308.03717` | 2026-12-07 | **VERIFIED** |
| R8 | Krönke M. et al. (2022). *SegThy dataset paper*. PLOS ONE 17(7):e0268550, DOI: `10.1371/journal.pone.0268550`. | 3D freehand tracked ultrasound + VIBE MRI of 28 healthy volunteers (thyroid, carotid arteries, internal jugular veins). | PLOS ONE / TUM CAMP | 2026-12-07 | **VERIFIED** |
| R9 | Munsterman et al. (2024). *Deep learning segmentation on 3D thyroid ultrasound (SegThy)*. WFUMB Ultrasound Open, 2:100055. | U-Net benchmarking on SegThy (thyroid, common carotid, internal jugular). Specific Dice figures (0.934 / 0.924 / 0.897) from preliminary notes; verify full table in PDF before citing numerically. | WFUMB / UTwente / AmsterdamUMC | 2026-12-07 | **PARTLY VERIFIED** (paper confirmed; exact per-organ Dice numbers UNVERIFIED from full PDF) |
| R10 | Alsharid et al. (2025). *SonoDQS / Catalogue of 72 public ultrasound datasets and 56 open-source models*. npj Digital Medicine 8, 777. | Comprehensive quality-scored directory of public ultrasound datasets & models. | npj Digital Medicine / PMC | 2026-12-07 | **VERIFIED** |
| R11 | IEC 61685 (*Ultrasonics – Flow measurement systems – Flow test object*). | Standard targets quoted across TMM literature: speed of sound $1540 \pm 15$ m/s, attenuation $0.5 \pm 0.05$ dB/cm/MHz. Primary paywalled IEC PDF not opened; treated as literature-quoted benchmark target. | IEC / TMM literature | 2026-12-07 | **PARTLY VERIFIED** (literature-quoted; full IEC PDF behind paywall) |

---

## 2. Open-Source Tools & Reference Repositories

| Tool / Repo | Purpose | Licence | Verification Status & Notes |
|---|---|---|---|
| `CadQuery` | Parametric Python CAD + STL export | **Apache-2.0** | **VERIFIED** (installing & testing locally on Python 3.11 arm64) |
| `trimesh` / `PyVista` | Watertight mesh validation & 3D viz | **MIT** | **VERIFIED** |
| `k-wave-python` (`waltsims/k-wave-python`) | Acoustic wave physics simulation | **GPL-3.0** | **VERIFIED** — pip dependency only; never vendor into MIT/Apache code |
| `MONAI` (`Project-MONAI/MONAI`) | Medical imaging DL utilities | **Apache-2.0** | **VERIFIED** |
| `segmentation_models_pytorch` | U-Net ResNet-34 architecture | **MIT** | **VERIFIED** |
| `Gymnasium` / `Stable-Baselines3` | In-silico needle RL (`NeedleEnv` + PPO) | **MIT** | **VERIFIED** |
| `googlecolab/google-colab-cli` | Remote Colab GPU execution | **Apache-2.0** | **VERIFIED** (`colab` CLI installed; OAuth login required by user) |
| `PlusToolkit/PlusLib` & `SlicerIGT` | Tracked ultrasound + mesh simulation | **BSD-3-Clause** | **VERIFIED** (metadata/licence); not installed locally in Stage 1 |
| `sofa-framework/sofa` | Soft-tissue FEM mechanics | **LGPL-2.1** (core) / **GPL-2+** (apps) | **VERIFIED** (metadata/licence); deferred to Stage 2+ |
| `kelu124/echomods` / Murgen | DIY single-element acoustic kit | **TAPR OHL** | **VERIFIED** (not a medical scanner; optional coupon pulse-echo) |
| `morganjroberts/open-UST` | Open ultrasound tomography array | Open-source hardware/SW | **VERIFIED** (research imaging, out of Stage 1 scope) |
| `CrazyBlackStone/Universal-Tensile-Testing-Machine` | Low-cost Arduino/load-cell tester | **CC BY-NC-SA 4.0** (HW) | **VERIFIED** (non-commercial only) |
| `ASMI` (`PMC11564920`) | Automated Soft Matter Indenter (<$500) | **MIT** | **VERIFIED** (7 kPa–67 MPa range fits soft gels) |
| `GeorgeBatch/ultrasound-nerve-segmentation` | Kaggle nerve U-Net reference | **MIT** | **VERIFIED** |
| `ooleksyuk/kaggle-ultrasound-nerve-segmentation`, `elbernante/nerve-segmentation`, `smistad/Nerve-Segmentation` | Kaggle nerve reference repos | Check repo headers before reuse | **UNVERIFIED** (reference reading only; do not copy blindly) |
