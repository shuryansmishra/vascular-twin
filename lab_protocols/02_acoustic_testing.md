# Lab Protocol 02: Acoustic Characterization (Speed of Sound & Attenuation)

**Target Template:** `lab_data/acoustic_coupons.csv`  
**Targets (IEC 61685 literature-quoted):** $c \approx 1540 \pm 15$ m/s, $\alpha \approx 0.5 \pm 0.05$ dB/cm/MHz.

## Procedure (Pulse-Echo Substitution or Clinical Scanner Method)
1. Measure coupon thickness $d$ (mm) at 3 points with digital calipers; record mean thickness.
2. **Pulse-echo water-bath method (preferred if transducer/pulser or open-source kit available):**
   - Record reference water round-trip time-of-flight $t_w$ ($\mu$s) and echo amplitude $A_w$ at known water temperature ($c_w \approx 1482$ m/s at $20^\circ$C).
   - Insert coupon of thickness $d$ in path; record sample arrival shift $\Delta t$ and attenuated echo amplitude $A_s$.
   - Compute sample speed of sound and attenuation, and record `recipe_id`, `thickness_mm`, `time_of_flight_us`, `speed_m_s`, `attenuation_db_cm_mhz`, `frequency_mhz`, `operator`, `date`, `instrument`.
3. **Clinical scanner fallback:** Place coupon on a calibrated acoustic reflector plate in water/gel; measure apparent reflector depth shift $d_{\text{app}}$ to estimate $c \approx 1540 \cdot (d_{\text{true}} / d_{\text{app}})$.
4. Run at least $n \ge 3$ independent measurements per coupon/recipe.
