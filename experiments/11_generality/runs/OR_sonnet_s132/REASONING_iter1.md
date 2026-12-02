# REASONING iter1

## Observed
- v1 OR logit is a constant (-10). The OR window (14 mil, 1750 rpm) had a z-scored envelope line at BPFO of 3.3
  (1-3 kHz band) and 2.2 (3-6 kHz); 2xBPFO ~0.4, BPFI/BSF/2xBSF/FTF ~0-1.3 (below any threshold).
- 5 healthy windows: z at BPFO between -0.1 and 0.4 in all bands (their large peaks, 3.7-4.6 in 3-6 kHz, are at other
  frequencies and were already ignored by v1).
- v1 scored the OR window IR 0.69 / B 0.75 (noise), so nothing else competes.

## Change
- Added a 4th template "OR" = [(BPFO, 1.0)], BPFO from `t2w_base.fault_orders()`, read through the same pipeline
  (filter bank, envelope, Fourier, per-band z-score, bin gather +-1%+1 Hz, max over bands). Only one harmonic: an
  outer-race defect sits in a fixed position so the BPFO line is the stable one; 2xBPFO was ~0.4 so averaging it in
  would dilute the evidence.
- OR logit = (TAU / 2.0) * z_BPFO, i.e. OR beats the constant Normal logit (TAU=3) when the BPFO z exceeds 2.0.
  Reason for 2.0 rather than 3: one line, no averaging over harmonics, so false alarm per bin at z>2 is a few percent;
  healthy values observed were <=0.4 (this threshold is a single value chosen by inspection with that argument, not a search).
- IR and B weights/slots are identical to v1 (verified: IR/B logits equal to v1 to 0.0 on all 6 windows), so their behaviour on unseen classes is preserved. The new BPFO bins do not overlap shaft harmonics (3x=87 Hz, 4x=117 Hz vs BPFO ~105 Hz at 1750 rpm), nor IR/B bins.

## Expected on these cases
Window 0 (OR): logits N 3.0 / OR 5.0 -> OR. Healthy windows: OR logit 0.2-0.6 << 3 -> Normal. Expect 6/6.
Risk: the margin is thin-ish for weaker OR faults (small defects with z<2 will still be missed); IR/B windows with
strong 3.6x-related content could raise OR, untested for lack of examples.
