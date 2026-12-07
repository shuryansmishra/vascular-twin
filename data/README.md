# Data Directory & Dataset Cards

**Rule:** Raw datasets (`data/raw/`) and processed arrays (`data/processed/`) are excluded from Git via `.gitignore`. Never commit raw ultrasound images, masks, or credentials.

Run `python scripts/make_manifest.py` after adding any dataset to update `data/manifest.json` with SHA-256 checksums, file counts, and byte sizes.

---

## Dataset Cards

### D1. SegThy (3D Neck Ultrasound + MRI)
- **Source:** Hugging Face `MedOtter/SegThy` (`https://huggingface.co/datasets/MedOtter/SegThy`) / TUM CAMP (`https://www.cs.cit.tum.de/camp/publications/segthy-dataset/`)
- **Access Date:** **2026-12-07 (Downloaded locally to `data/raw/segthy/`, 162 HF files, 1,542,614,943 bytes total across unpacked tree)**
- **Licence:** **CC BY 4.0**
- **Citation:** Krönke M. et al. (2022), *PLOS ONE* 17(7):e0268550, DOI: `10.1371/journal.pone.0268550`
- **Verified Counts & Specs:** 28 volunteers; `us` config has 32 3D US volumes (16 subjects, left/right lobes, 12 MHz VF12-4, `0.12 mm` isotropic except `0.11 mm` on subjects `006`/`026`); `mri_multiclass` (14 subjects); `mri_thyroid` (28 subjects).
- **Label Map:** `0` background, `1` thyroid, `2` carotid left, `3` jugular vein left, `4` carotid right, `5` jugular vein right.
- **Download Command:** `.venv/bin/hf download MedOtter/SegThy --repo-type dataset --local-dir data/raw/segthy`
- **Verified Pitfalls (Handled in `src/phantom/data_prep.py` & `scripts/compute_neck_params.py`):**
  1. Left scans contain `{0,1,2,3}` and right scans contain `{0,1,4,5}` — never binarize masks blindly.
  2. Always split/group by `subject_id`, never `case_id`.
  3. Subject 005 MRI thyroid mask is 4-D upstream (mirror ships repaired copy + `originals/`).
  4. **Orientation verified on real files:** All 32 `us` volumes have `axcodes = ('L', 'P', 'S')` where the bright linear-probe skin interface lies at the **high-index `P` edge of axis 1**; both `compute_neck_params.py` and `load_segthy_2d_slices()` detect the probe edge from US intensity and flip axis 1 so skin sits at row 0.
  5. **`028_P3_1_left` annotation gap:** Upstream omits left jugular annotation (`{0,1,2}` only); `load_segthy_2d_slices()` skips `annotation_gap` volumes.
  6. Ignore `preview_*` configs (thumbnails) and `network_results/` (excluded upstream). Never pool scores across `mri_multiclass` and `mri_thyroid`.

### D2. Common Carotid Artery Ultrasound Images (Mendeley)
- **Source:** `https://data.mendeley.com/datasets/d4xt63mgjm/1` (`DOI: 10.17632/d4xt63mgjm.1`)
- **Access Date:** **2026-12-07 (Downloaded and unpacked locally to `data/raw/mendeley_carotid/`)**
- **Licence:** **CC BY 4.0**
- **Citation:** Momot A. (2022), *Common Carotid Artery Ultrasound Images*, Mendeley Data, v1.
- **Verified Counts & Specs:** **2,200 PNGs** (`1,100` in `US images/` + `1,100` identically named masks in `Expert mask images/`), `749 x 709` (`H x W x 3` RGB images; `uint8` `{0, 255}` masks), Mindray UMT-500Plus, L13-3s linear probe.
- **Verified View & Subject Grouping:**
  - **View:** Visual inspection confirms **short-axis (transverse cross-section)** views of the circular carotid lumen (`VIEW = "short"`).
  - **Subject Grouping:** Filenames carry 38 timestamped clip prefixes (`YYYYMMDDHHMMSS*VAS_slice_*.png` and `*EM VASCULAR_slice_*.png`). Cumulative sorted counts fall on exact multiples of **100** (`800` on `2022-01-12` + `300` on `2022-02-07` = **11 subjects × 100 images**). `experiments/e1_finetune.py` groups strictly by blocks of 100 (`mendeley_subj_00..10`) rather than clip prefixes so multiple clips from the same volunteer never leak across train/test.
  - **Mask Pairing:** Masks share identical filenames with images inside `Expert mask images/` (handled in `pair_image_mask_files()`).

### D3. Kaggle Ultrasound Nerve Segmentation (2016)
- **Source:** `https://www.kaggle.com/c/ultrasound-nerve-segmentation`
- **Access Date:** **2026-12-07 (Downloaded and unpacked locally to `data/raw/kaggle_nerve/`)**
- **Licence:** Kaggle Competition Terms (verify Data tab before any external redistribution)
- **Verified Counts & Specs:** **5,635** training images + **5,635** paired masks across **47** subjects (`420 x 580` `uint8` TIFs in `train/`), plus **5,508** unlabelled images in `test/` and `train_masks.csv`.
- **Verified Checks:** `verify_kaggle_rle_consistency()` confirmed **20/20 non-empty RLE masks** in `train_masks.csv` match `train/*_mask.tif` pixel-for-pixel (`0` mismatches).
- **Known Pitfalls:** Targets **brachial plexus nerves**, NOT blood vessels — use ONLY for the `scratch` vs `ImageNet` arm in E1 (simulation-then-real vessel pretraining does not apply). Never score on `test/` (no labels). Split strictly by subject (`subject` prefix `1..47`).

### D5. Real Phantom Scans & Coupon Measurements (Lab Data)
- **Location:** `data/raw/phantom_scans/` and `lab_data/*.csv`
- **Status:** `LAB DATA NEEDED` — zero measurements collected yet.
