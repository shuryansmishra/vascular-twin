# Lab Protocol 03: Mechanical Compression & Indentation Testing

**Target Template:** `lab_data/mechanical_coupons.csv`  
**Safety:** Follow load-cell range limits (pair soft gels with a low-range load cell, e.g., 5–50 N, rather than an uncalibrated 1 kN cell).

## Procedure
1. Calibrate the load cell against known reference weights before every session.
2. Test 3x3x3 cm coupons under unconfined compression or spherical indentation (e.g., ASMI `PMC11564920` or calibrated tabletop rig) at controlled quasi-static speed (e.g., 1 mm/s) up to 15–20% strain.
3. Record stress-strain curves and Shore 00 / 000 durometer readings at 3 non-overlapping locations per coupon ($n \ge 3$).
4. Compute secant / tangent elastic modulus (`modulus_kpa`) and append mean/n to `lab_data/mechanical_coupons.csv`.
5. For Stage 2 neck phantoms, also verify visually under ultrasound that the IJV compresses under light probe pressure while the thicker-walled carotid resists collapse.
