# REASONING iter2

## Observed
- iter1 (v1 + OR template BPFO w=1.0, 2xBPFO w=0.5) already classifies all 6 windows correctly
  (OR window: OR logit 3.57 vs Normal 3.00; healthy windows: OR logit 0.10-0.43). IR/B/Normal logits are
  bit-identical to v1.
- The healthy windows of this machine are dominated by **shaft-synchronous lines**: 4x shaft (114-116 Hz,
  z up to 5.3 in the 3-6 kHz band), plus 2x and 8x. These are normal-condition signatures (unbalance,
  misalignment, looseness, coupling) and are exactly the kind of line that a fault template must never
  pick up.
- iter1's OR slots do not check against them. With the 6205 geometry this is only partly an issue
  (the 2xBPFO slot, 206-212 Hz, overlaps the Hann main lobe of the 7x shaft line at ~202-204 Hz), but the
  network will be moved to other bearings/speeds. Portability probe (`probe_geom.py`, hypothetical
  geometry only, same healthy windows): if BPFO were 3.95x, iter1 would call 4 of 5 healthy windows OR;
  with BPFO 3.85x, 2 of 5. That breaks v1's main property (no false alarms).
- The OR window also shows BPFO-1x / BPFO-2x lines (rotating-load modulation). I did **not** add them:
  for a fixed outer-race defect they are optional (they need an unbalance/rotating load), so putting them
  in the mean would dilute the score of a clean OR fault; adding them only because this one window has them
  would be fitting to the case.
- Known residual collision, not changed: 3xBSF (7.07x) lies 2.9 Hz from 2xBPFO (7.17x), inside one Hann
  main lobe (+-4.0 Hz), so a 0.5 s window cannot separate them. Risk is low: it is an odd ball harmonic
  (ball faults are dominated by even harmonics, which the B template scores), and it enters the OR score
  with weight 1/3 only, so a ball fault would need 3xBSF > 3x its even-harmonic level to be called OR.

## Changed (only the OR template; IR, B, Normal untouched => v1 behaviour on IR/B preserved exactly)
- **Shaft-synchronous mask on the OR slots.** Bins within +-2/T of any integer shaft harmonic n*fr are
  removed from each OR slot. T = L/FENV = 0.495 s is the envelope length and 2/T = 4.04 Hz is the half-width
  of the Hann main lobe, i.e. the region a pure shaft line occupies and the resolution limit for telling two
  lines apart. Shaft lines are taken at exactly rpm/60 (speed is a measured input; shaft lines do not slip,
  unlike ball-pass lines, which keep v1's 1 % + 1 Hz tolerance). BPFO is non-synchronous by construction
  (geometry + slip), so a genuine OR line survives whenever it is resolvable from shaft lines.
- **If the mask removes a whole slot** (k*BPFO closer than 2/T to a shaft harmonic), that line is physically
  indistinguishable from a healthy line at this resolution: it gets weight 0, and the weighted mean keeps the
  template's nominal divisor (1.5), so a masked line can only lower the OR score. At that speed OR loses
  sensitivity, but the detector keeps v1's no-false-alarm property.
- Everything else (filter bank, envelope, Fourier, z-score, bin tolerance, harmonic weights, TAU=3 rule)
  is as in iter1/v1. All fault frequencies come from `t2w_base.fault_orders()`.

Effect on the 6205 at these speeds: BPFO slot unchanged (nearest shaft lines 3x/4x are > 11 Hz away);
2xBPFO slot loses its lower 2-3 bins (those inside the 7x shaft lobe), keeping the bins around 2xBPFO itself
(e.g. 209-212 Hz at 1750 rpm).

## Expected on these cases
All 6 correct, same as iter1: window 0 -> OR (logits N/IR/B/OR = 3.00/0.02/0.60/3.57), windows 1-5 -> Normal
(OR logit 0.08-0.43; window 3 drops from 0.10 to 0.08 because a 7x-lobe bin is masked). Margin on the OR case
is still modest (~0.57 z); I did not raise it with case-driven changes.
