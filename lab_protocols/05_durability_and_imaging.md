# Lab Protocol 05: Durability, Leak & Imaging Validation

**Target Templates:** `lab_data/durability_log.csv` & `lab_data/imaging_validation.csv`

## Durability Log
1. Weigh the sealed phantom block (`weight_g`) at baseline (Day 0) and weekly thereafter to quantify moisture/dehydration loss.
2. Perform controlled repeated punctures using 18–21 G needles along an indexed grid (e.g., checkpoints at 10, 25, 50, 100 punctures).
3. Pressurize the lumen gently with coloured fluid using a syringe and inspect ports/puncture sites for leaks (`leak`: `yes`/`no`).
4. Scan after each puncture milestone and log whether permanent bright air/needle tracks appear (`image_quality_note`).

## Imaging Validation (Digital Twin vs Real Scan)
1. Scan each vessel with a linear probe (7–15 MHz); record `scanner`, `probe`, and `frequency_mhz`.
2. Save raw B-mode PNGs + scanner settings in `data/raw/phantom_scans/` for `experiments/e2_domain_gap.py`.
3. Measure lumen diameter (`measured_diameter_mm`), depth to top (`measured_depth_mm`), and Contrast-to-Noise Ratio (`cnr`) into `lab_data/imaging_validation.csv`.
4. Run `python scripts/analyze_lab_data.py` to compute `|measured - CAD|` errors.
