# Automated Design-Rule Check Report (`Does It Fit?`)

> [!NOTE]
> Every numeric rule limit below (`3 mm` wall margin, `1/3` needle-to-vessel ratio, `60 dB` dynamic range, `40 x 10 mm` probe footprint) is an **engineering proposal** to confirm with your supervisor, not an external medical standard.

## Phantom Configuration: `peripheral_vata_stage1`

| Rule | Description | Measured Value | Proposed Limit | Status |
|---|---|---|---|---|
| `DRC-01` | Block fits housing & mould fits printer bed | block=(178,102,32), mould=(194,118,36) mm | housing<=[200.0, 140.0, 60.0], bed<=[220.0, 220.0, 250.0] | **PASS** |
| `DRC-02` | Minimum tissue margin to faces & adjacent vessels | 7.50 mm | >= 3.00 mm (proposed) | **PASS** |
| `DRC-03` | Needle OD to smallest lumen diameter ratio | 0.254 (1.27 / 5.0 mm) | <= 0.333 (18G max OD <= D/3, proposed) | **PASS** |
| `DRC-04` | Round-trip attenuation loss at max vessel bottom depth | 24.0 dB @ 10.0 MHz, 24.0 mm | <= 60.0 dB (proposed) | **PASS** |
| `DRC-05` | Probe footprint fits flat top scan surface | top=(178 x 102) mm | >= (40 x 10) mm (proposed) | **PASS** |
| `DRC-06` | Mould demouldable & cores pull-out along +X without undercuts | open-top mould + axial pull cores | draft-free axial pull (proposed) | **PASS** |
| `DRC-07` | Continuous fluid path with upward air-bleed slope | upward bleed >= 0.5 mm | > 0.0 mm upward exit slope (proposed) | **PASS** |

## Phantom Configuration: `neck_ijv_carotid_stage2`

| Rule | Description | Measured Value | Proposed Limit | Status |
|---|---|---|---|---|
| `DRC-01` | Block fits housing & mould fits printer bed | block=(160,120,45), mould=(176,136,49) mm | housing<=[200.0, 160.0, 70.0], bed<=[220.0, 220.0, 250.0] | **PASS** |
| `DRC-02` | Minimum tissue margin to faces & adjacent vessels | 3.07 mm | >= 3.00 mm (proposed) | **PASS** |
| `DRC-03` | Needle OD to smallest lumen diameter ratio | 0.214 (1.27 / 5.9 mm) | <= 0.333 (18G max OD <= D/3, proposed) | **PASS** |
| `DRC-04` | Round-trip attenuation loss at max vessel bottom depth | 22.7 dB @ 12.0 MHz, 18.9 mm | <= 60.0 dB (proposed) | **PASS** |
| `DRC-05` | Probe footprint fits flat top scan surface | top=(160 x 120) mm | >= (40 x 10) mm (proposed) | **PASS** |
| `DRC-06` | Mould demouldable & cores pull-out along +X without undercuts | open-top mould + axial pull cores | draft-free axial pull (proposed) | **PASS** |
| `DRC-07` | Continuous fluid path with upward air-bleed slope | upward bleed >= 0.5 mm | > 0.0 mm upward exit slope (proposed) | **PASS** |
