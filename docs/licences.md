# Software, Hardware & Dataset Licences

**Last Checked:** 2026-12-07

## 1. Software Dependencies
| Package / Repo | Licence | Usage Mode in This Project | Compliance Note |
|---|---|---|---|
| Python stdlib / project code | **TBD with supervisor** (proposed: **MIT** or **Apache-2.0** for code; **CC BY 4.0** for docs/CAD, or **GPL-3.0** if distributing bundled with k-Wave) | Original code in `src/`, `experiments/`, `scripts/` | See GPL-3.0 note below before choosing final `LICENSE`. |
| `k-wave-python` | **GPL-3.0** | Installed via `uv pip install k-wave-python` as an optional Level-2 wave-physics backend | **IMPORTANT:** Do NOT copy/vendor `k-wave-python` source code into this repo. Because GPL-3.0 is strong copyleft, if you distribute a combined work that relies on `k-wave-python`, supervisor approval is needed on whether to release the combined project under GPL-3.0 or keep `k-wave-python` strictly as an optional external plugin/runtime dependency. |
| `cadquery` / `cadquery-ocp` | **Apache-2.0** (OCP wraps LGPL-2.1 OpenCASCADE) | Pip/uv dependency for CAD | Permissive for our Python scripts; preserve notices if redistributing binaries. |
| `trimesh`, `pyvista`, `numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-image`, `scikit-learn`, `pytest`, `ruff`, `gymnasium`, `stable-baselines3`, `segmentation-models-pytorch` | **MIT** / **BSD-3-Clause** / **PSF** | Pip/uv dependencies | Permissive. |
| `torch`, `torchvision`, `monai`, `SimpleITK`, `opencv-python-headless`, `huggingface_hub`, `streamlit` | **BSD-3-Clause** / **Apache-2.0** | Pip/uv dependencies | Permissive. |
| `google-colab-cli` | **Apache-2.0** | CLI tool for remote Colab GPU runs | Permissive. |
| `PlusLib`, `SlicerIGT` | **BSD-3-Clause** | Future lab integration (not bundled) | Permissive. |
| `SOFA` | **LGPL-2.1** (core) / **GPL-2+** (apps) | Future FEM mechanics (not bundled) | Keep decoupled if used later. |
| `GeorgeBatch/ultrasound-nerve-segmentation` | **MIT** | Reference reading only | Permissive with attribution. |

## 2. Open Hardware References (Reference Only)
| Project | Licence | Implication |
|---|---|---|
| `ASMI` (`PMC11564920`) | **MIT** | Permissive hardware/software reuse with attribution. |
| `CrazyBlackStone/Universal-Tensile-Testing-Machine` | **CC BY-NC-SA 4.0** (HW) | **Non-commercial only**, share-alike. |
| `kelu124/echomods` / Murgen | **TAPR OHL** | Open hardware terms apply if fabricating/distributing PCB/designs. |

## 3. Datasets & Commercial Benchmarks
| Resource | Licence / IP Status | Rule |
|---|---|---|
| `MedOtter/SegThy` (TUM CAMP) | **CC BY 4.0** | Cite Krönke et al. (2022), *PLOS ONE* 17(7):e0268550. Do not upload raw data to Git. |
| Mendeley Carotid (`10.17632/d4xt63mgjm.1`) | **CC BY 4.0** | Cite Agata Momot (2022), Mendeley Data. Do not upload raw data to Git. |
| Kaggle Ultrasound Nerve (`ultrasound-nerve-segmentation`) | **Kaggle Competition Rules** | Accept rules on Kaggle; verify terms; do not redistribute data. |
| `kidneyUS` (`rsingla92/kidneyUS`) | **CC BY-NC-SA 4.0** | Non-commercial, share-alike. Not downloaded. |
| Blue Phantom BPIJ500 (`SimulexUS`) | **Patented / Proprietary** | Benchmark reference ONLY — **never copy** proprietary tissue compositions. |

## 4. Proposed Repository License Options (For Supervisor Sign-Off)
1. **Option A (Recommended):** **Apache-2.0** (or **MIT**) for original project code + **CC BY 4.0** for docs/CAD/measurement CSVs, keeping `k-wave-python` strictly as an optional `[wave]` extra dependency not required for core MIT/Apache workflows.
2. **Option B:** **GPL-3.0** for the entire repository if `k-wave-python` is treated as a mandatory core dependency in distributed builds.
