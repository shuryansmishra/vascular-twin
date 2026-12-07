# Google Colab CLI Execution Guide & GPU Log

**Tool:** `google-colab-cli` (`colab`, Apache-2.0) — installed in `/Users/shuryansmishra/.local/bin/colab`.  
**Why Colab:** Local machine is a MacBook Air (`arm64`, 8 GB RAM, no CUDA GPU). Use Colab T4 GPU for Experiment E1 (`experiments/e1_finetune.py`) and E2 checkpoint evaluation (`experiments/e2_domain_gap.py`), and keep local work on CPU.

## 1. Preprocessed Compact `uint8` `.npz` Bundles & 15 MB Upload Chunks
Generated via `scripts/prepare_e1_bundles.py` under `data/processed/` (gitignored; `(N, 192, 256)` `uint8` images scaled back to `[0, 1]` `float32` on load):
- `data/processed/mendeley_carotid.npz` — `26 MB` (`1,100` frames, `11` chronological subject blocks)
- `data/processed/segthy_2d.npz` — `19 MB` (`930` slices across `16` subjects)
- `data/processed/kaggle_nerve.npz` — `124 MB` (`3,000` sampled frames across `47` subjects; scratch vs ImageNet arms only via `--no-sim-arm`, since nerve != vessel)

> [!IMPORTANT]
> Colab's Jupyter `/api/contents/` endpoint throws `500 Server Error` on missing subdirectories or large single payloads. Upload `15 MB` tar-gz chunks (`data/processed/colab_chunks/colab_pkg.tar.gz.part_*`, `~45 MB` total across 3 parts) directly to `/content/`; `experiments/colab_e1_runner.py` automatically concatenates and extracts them into `/content/`.

## 2. Running Full 3-Seed Experiment E1 + E2 on Colab T4
Run this block in your Mac Terminal (no `#` comments inside interactive `zsh`):
```zsh
cd /Users/shuryansmishra/Desktop/fr_reserch_final_required
colab new --gpu T4 -s phantom-e1
colab install -s phantom-e1 segmentation-models-pytorch albumentations
for f in data/processed/colab_chunks/colab_pkg.tar.gz.part_*; do colab upload -s phantom-e1 "$f" "/content/${f##*/}" || break; done
colab exec -s phantom-e1 -f experiments/colab_e1_runner.py
mkdir -p runs/$(date +%F)
colab download -s phantom-e1 /content/reports/e1 runs/$(date +%F)/e1
colab download -s phantom-e1 /content/reports/e2_domain_gap_REAL_MENDELEY.csv runs/$(date +%F)/e2_domain_gap_REAL_MENDELEY.csv
colab download -s phantom-e1 /content/reports/e2_domain_gap_REAL_SEGTHY.csv runs/$(date +%F)/e2_domain_gap_REAL_SEGTHY.csv
colab log -s phantom-e1 > runs/$(date +%F)/colab_e1.log
colab stop -s phantom-e1
```
**CRITICAL:** Always run `colab stop -s <name>` immediately after downloading results!

Optional (`kaggle_nerve.npz`, `124 MB` across `9` chunks): before `colab exec -s phantom-e1 -f experiments/colab_e1_runner.py`, also upload `data/processed/kaggle_chunks/kaggle_pkg.tar.gz.part_*` to `/content/`.

## 3. Alternative: Kaggle GPU (`T4 x2` / `P100`, 30 hrs/week free)
If Colab refuses allocation, run the exact same pipeline privately on Kaggle:
1. Archive generated locally: `data/processed/kaggle_upload_bundle.tar.gz` (`45 MB` — `src/phantom/`, `experiments/`, `mendeley_carotid.npz`, `segthy_2d.npz`).
2. Open <https://www.kaggle.com/code> -> **New Notebook** -> **File -> Import Notebook** -> select `experiments/kaggle_e1_notebook.ipynb`.
3. In right sidebar: **Session options -> Accelerator -> GPU T4 x2** (or **P100**) and **Internet -> ON**.
4. Right sidebar **+ Add Input -> Upload**: upload `data/processed/kaggle_upload_bundle.tar.gz` (keep visibility **Private**; optionally also upload `data/processed/kaggle_nerve.npz`).
5. Click **Run All** (~5–8 min), then download `e1_outputs.zip` from the right **Output** pane into `runs/$(date +%F)/`.

## 4. GPU Time & Cost Log
| Date | Session | Task | GPU Type | Duration | Status |
|---|---|---|---|---|---|
| 2026-12-07 | `phantom-e1` (Colab) | T4 auth + session creation check | T4 | < 1 min | Authenticated & stopped cleanly (`500` upload fixed via `uint8` + `15 MB` chunks) |
| 2026-12-07 | `shuryans/phantom-vascular-e1-gpu` (Kaggle CLI) | Full 3-seed E1 (`REAL_MENDELEY`, `REAL_SEGTHY`) + E2 checkpoints | Tesla T4 | 44.5 min (`2672 s`) | **COMPLETE** (`runs/2026-12-07/` & `reports/e1/`, `reports/e2_domain_gap_REAL_*.csv`) |
