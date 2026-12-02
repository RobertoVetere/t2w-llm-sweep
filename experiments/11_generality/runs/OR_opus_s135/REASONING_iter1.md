# REASONING iter1

## Observed
- v1 has no outer-race (OR) path: its OR logit is a constant -10, so the 7-mil OR window (#0, 1730 rpm) was called Normal.
- report_v1 shows the OR window has a strong envelope line at BPFO (z = 10.6 in the 1-3 kHz band, 11.6 in 3-6 kHz) and at 2xBPFO (z = 6.8 / 4.0). There are no 1x shaft sidebands and no BPFI/BSF lines. The healthy windows have z of about 0 at BPFO and 2xBPFO in every band.
- That is what the textbook says: a defect on the fixed outer race is hit by every ball, which gives an unmodulated impulse train at BPFO x f_shaft.

## Changed
- Added an OR template, the same mechanism v1 uses for IR and B: z-scored envelope spectrum, then the max over a +-(1% + 1 Hz) window around each line, then the weighted mean of the harmonics, then the best band.
  - BPFO with weight 1.0, 2xBPFO with weight 0.5 (normalised to sum to 1). Both come from `fault_orders()`.
  - No shaft sidebands, because a fixed defect is not modulated by rotation.
  - 3xBPFO (10.75x) is left out because it collides with 2xBPFI (10.83x), and an IR fault would then light up OR.
  - 2xBPFO gets half weight because 3xBSF (7.07x) is only 0.1x away. A ball defect is mostly seen at even BSF harmonics, but the fundamental, which is unique, should still dominate.
- The OR logit is now the template score, compared with the same a-priori Normal logit TAU = 3 (a 3-sigma line) as IR and B. No new thresholds.
- The Normal, IR and B paths are formula-for-formula the same as v1. Their logits on all 6 cases match v1 exactly.

## Results
| # | true | logits N/IR/B/OR | pred |
|---|---|---|---|
| 0 | OR | 3.00 / 0.33 / 0.15 / 9.41 | OR |
| 1-5 | Normal | OR logit 0.06 to 0.49 | Normal |

I expect all 6 to be correct (balanced accuracy 1.0). The OR margin is about 6.4 above TAU, and the healthy OR scores stay at least 2.5 below TAU.

Synthetic sanity check (`tools/synth.py`, not used to set any weights): IR impulse trains (shaft-modulated, at 1730, 1750, 1772 and 1797 rpm) gave OR <= 0.85 and were classified IR. Ball trains (2xBSF, FTF-modulated) gave OR <= 0.51 and were classified B. The OR trains scored about 8.5 and were classified OR. White noise was classified Normal.
