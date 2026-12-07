# Lab Protocol 01: Casting Tissue Coupons & Vascular Phantoms

**Safety First:** Read the SDS for PVA, borax, glycerol, silicone, and scatterer powders (talc, graphite, cellulose) before handling. Wear nitrile gloves, eye protection, and lab coat; work in a ventilated area when heating PVA solutions or mixing fine powders. **Training/research phantoms only — never clinical or human use.**

## Stage 1A: 3x3x3 cm Material Coupons (One Variable Per Coupon)
1. Assign a unique `recipe_id` in `recipes/recipes.csv` (base, %, scatterer type, scatterer %, cure/cycles, date, operator).
2. **Candidate A — PVA Cryogel (Nisar et al., 2020, `PMC7419379`):**
   - Dissolve **10% w/w PVA** (MW 146,000–186,000, 99%+ hydrolyzed) in distilled water under controlled heating with magnetic stirring until clear.
   - Disperse scatterer (**0.05% w/w talc** for tissue bulk; **2.5% w/w talc** for vessel-wall reference) slowly to avoid clumping.
   - Degas via vacuum chamber or slow resting + surface bubble skimming.
   - Pour into 30 x 30 x 30 mm sealed PLA moulds; run freeze-thaw cycles (**-20 °C for 6 h**, slow thaw to **15 °C for 10 h**, logging exact temperature and cycle count).
3. **Candidate B — Guar-Borax Self-Healing Gel (SonoGuar, Bikkani et al., 2026):**
   - Unit yield (~485 g): pre-mix **20 g guar gum** with **20 g canola oil** (oil-slurry technique to prevent clumping/air), add **340 g distilled water** + **20 g vegetable glycerol**, then crosslink with **4.3 g (0.5 tsp) borax dissolved in 81 g water**.
   - Mix steadily to minimize trapped air; label coupons and seal in airtight containers to monitor dehydration.
4. **Silicone Skin / Reference Check:** Cast a thin (1–1.5 mm) pigmented silicone skin sheet only; do NOT use silicone for the main acoustic bulk ($c \approx 1000$ m/s causes $1.54\times$ depth distortion).

## Stage 1B: Full Phantom Block Assembly
1. Print open-top mould and pull-out lumen cores from `reports/cad/*.stl`.
2. Seal PLA layer lines (primer/varnish or food-safe mould release) and verify cores slide smoothly out of the +X port holes.
3. Fix tubing (Stage 1) or pull-out cores (Stage 2) under mild tension so they do not sag or float during casting.
4. Pour degassed TMM, cure/freeze-thaw, pull cores smoothly (do not melt cores if using PVA-c), fit luer ports at both ends, flush with coloured water/blood-mimicking fluid, and bleed air from the elevated exit port.
5. Cast thin silicone skin layer on top and mount rigid landmarks (neck stage).
