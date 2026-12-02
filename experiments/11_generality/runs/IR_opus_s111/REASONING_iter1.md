# REASONING — iteration 1

## What I observed
- v1 has no IR template: its IR logit is the constant -10, so an inner-race fault can never be
  predicted. The missed window (#0, IR 7 mils, 1730 rpm) shows a textbook IR envelope spectrum
  (analysis script `ana1.py`, using v1's own layers up to the z-scored envelope spectrum):
  - band 3-6 kHz: z = 9.7 at BPFI (155 Hz = 5.38x), z = 5.7 at 2xBPFI (310 Hz), 3.6 at 3xBPFI;
  - band 1-3 kHz: z = 9.0 at BPFI, 6.7 at 2xBPFI. These are the largest lines in the spectrum.
  - Shaft-rate sidebands BPFI +/- 1x are essentially absent (z < 1.5): no strong load-zone
    modulation in this window, so the detector must not require them.
- Healthy windows (#1-#5): z at BPFI and 2xBPFI <= 0.5 in every band. Their only strong line
  is at ~3.95x shaft (~115 Hz, z 4-5 in 3-6 kHz), which is not a bearing frequency of this
  geometry (BPFO 3.585x, 2xBSF 4.71x, BPFI 5.415x) and falls in no template's window.

## What I changed (`iter1.py`, class `Net(rpm)`)
1. Added an IR template, `[(BPFI, 1.0), (2xBPFI, 0.5)]`, from `t2w_base.fault_orders()`.
   Same machinery as B/OR: max of the z-score within +/-(1 % + 1 Hz) of each harmonic, weighted
   mean of the harmonics, max over bands.
   - Fundamental weighted most: in an impact train the envelope energy concentrates at the
     fundamental and harmonics decay.
   - 2xBPFI (10.83x) is only 0.076x (~2.2 Hz) from 3xBPFO (10.75x), inside the tolerance
     window. Weight 0.5 caps the leakage of an outer-race fault into the IR score at 1/3 of its
     3xBPFO z-value, while OR keeps its full BPFO + 2xBPFO score. (3xBPFO is not in the OR
     template, so OR's score is unaffected.)
   - No sidebands: they depend on the load zone and were absent in the observed fault.
2. IR head row = 1 x IR score, bias 0 — the same rule as B and OR. Normal stays at the a-priori
   threshold TAU = 3 (a fault needs a >3-sigma pattern in the envelope spectrum).
3. Nothing else changed: filters, envelope, Fourier, z-score, B and OR templates and weights are
   v1's. I verified the B and OR logits on all 6 windows are bit-identical to v1, and that the IR
   windows (+/-2.6 Hz at BPFI, +/-4.2 Hz at 2xBPFI) do not overlap any B/OR window for
   1730-1797 rpm. So v1's behaviour on B and OR faults is preserved except where a B/OR window
   also has a >3-sigma BPFI line strong enough to beat its own template score.

## Expected result on these cases
| # | true | logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | IR | 3.00 / 8.36 / 0.32 / 0.43 | IR |
| 1-5 | Normal | 3.00 / <=0.33 / <=0.23 / <=0.38 | Normal |

6/6 correct, balanced accuracy 1.0, still no false alarms (healthy IR score <= 0.33, far below
TAU = 3). The IR margin is large (8.36 vs 3), so it should hold for weaker IR faults too.

## Risks / ideas for later iterations
- An outer-race fault with a very strong 3xBPFO and weak fundamental could raise IR; the 0.5
  weight is the mitigation. A stricter alternative is to shrink the 2xBPFI window so it excludes
  k x BPFO lines.
- If a later IR fault shows strong load-zone modulation (energy spread into BPFI +/- 1x
  sidebands), adding sidebands as an alternative slot (max over BPFI, BPFI +/- fr) could help.
