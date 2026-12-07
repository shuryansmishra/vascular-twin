# Lab Protocol 04: Needle Puncture Force-Depth Testing

**Target Template:** `lab_data/needle_force_traces.csv`  
**Safety:** Sharps safety mandatory — use needle-safe sharps containers, never recap needles by hand, keep hands clear of insertion axis. Training/bench fixture only.

## Procedure
1. Mount a fresh 18 G, 19 G, 20 G, or 21 G sharp, unbent needle onto the force sensor / linear actuator carriage.
2. Zero the axial force sensor in air before skin contact.
3. Drive the needle vertically or at standard $30^\circ$–$45^\circ$ cannulation angle at constant speed (e.g., 2 mm/s) toward a target vessel.
4. Log `(trace_id, depth_mm, force_N, needle_gauge)` continuously.
5. Repeat across fresh puncture sites ($n \ge 5$ traces per gauge) and label skin-entry peak, vessel-wall puncture drop, and post-puncture shaft friction.
