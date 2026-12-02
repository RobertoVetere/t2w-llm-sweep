# REASONING iter1

## Observed
- v1 has no OR template; its OR logit is a constant -10, so the OR window (#0, 7 mils, 1730 rpm) fell to Normal.
- report_v1: on the OR window the envelope spectrum has z = 10.7 / 11.5 at BPFO (bands 1-3 kHz, 3-6 kHz)
  and z = 6.5 / 4.0 at 2xBPFO; no line at BPFI, BSF or FTF. Healthy windows show z <= 0.2 at BPFO/2xBPFO.
  This is the textbook outer-race signature: a stationary defect in the load zone, hit at BPFO with nearly
  constant force, so a clean comb at k*BPFO without shaft-rate sidebands.

## Changed
- Added an OR template built only from `fault_orders()`: BPFO (weight 1.0) and 2xBPFO (weight 0.5),
  scored as the weighted mean of the max z in a +-(1 % + 1 Hz) window, best band - exactly the same
  mechanism and tolerance as the IR/B templates.
- Harmonic choice by collision check with the other templates (6205 orders):
  - 3xBPFO = 10.75 is excluded: it nearly coincides with 2xBPFI = 10.83 (gap ~2 Hz < tolerance ~4 Hz),
    so an IR fault would raise the OR score.
  - 2xBPFO = 7.17 lies near 3xBSF = 7.07, which a ball fault can excite; half weight limits that crosstalk
    to 1/3 of the 3xBSF z-score, while the fundamental still carries the OR decision.
- OR logit = OR score with unit weight, compared with the unchanged Normal constant TAU = 3 (a priori z
  threshold of v1). No new threshold was introduced.
- IR and B templates, filter bank, envelope, Fourier and head for Normal/IR/B are byte-for-byte the v1
  formulas; verified the Normal/IR/B logits equal v1's on all 6 windows. So IR/B behaviour is preserved
  except when the OR comb is the strongest evidence.

## Expected / measured on these cases
| # | true | logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | OR | 3.00 / 0.21 / 0.12 / 9.37 | OR |
| 1-5 | Normal | 3.00 / <=0.33 / <=0.33 / <=0.37 | Normal |

6/6 correct (balanced accuracy 1.0). Margin is wide on both sides: OR 9.4 vs TAU 3; healthy OR scores <= 0.4.

## Risks for other machines
- Mixed faults or a ball fault with a strong 3xBSF could raise OR to about 1/3 of that line's z.
- For geometries where k*BPFO approaches BPFI harmonics or 2xBSF/4xBSF, the harmonic set should be
  re-checked (the collision argument above is the rule to apply).
