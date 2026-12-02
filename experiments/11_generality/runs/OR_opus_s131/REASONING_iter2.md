# REASONING iter2

## Observed
- iter1 already gets 6/6 (OR window: OR logit 9.37 vs TAU 3; healthy windows: OR <= 0.37).
  The cases themselves give no further error to fix, so the remaining room is in specificity and in
  portability to other geometries, which must be argued from physics.
- iter1's OR template was picked by hand for the 6205: BPFO (w 1) + 2xBPFO (w 0.5). Checked in Hz with
  v1's own search tolerance (1 % + 1 Hz each side): at 1730-1797 rpm the 2xBPFO window overlaps the
  3xBSF window (e.g. 206.7 Hz vs 203.8 Hz at 1730 rpm, tolerances ~3 Hz each). A ball fault that excites
  3xBSF would therefore push 1/3 of that z-score into the OR logit (z=10 at 3xBSF -> OR 3.3 > TAU: false OR).
- 3xBPFO overlaps 2xBPFI (iter1 already excluded it, by hand). 4xBPFO and the fundamental are clean.

## Changed (only the OR template; filter bank, envelope, Fourier, z-score, IR/B templates, TAU unchanged)
- `or_template(fr)` now chooses OR harmonics with a geometry/speed rule instead of a hand list:
  candidates k*BPFO, k = 1..3 (same top order as v1's 3xBPFI), weight 1/k (slip jitter smears harmonic k
  k-times more, so its peak falls ~1/k). A harmonic is kept only if its search window does not overlap the
  window of any line produced by another condition: k*BPFI (k=1..3), BPFI +-1x/+-2x shaft sidebands,
  k*BSF (k=1..4), shaft 1x..3x - all from `fault_orders()`, evaluated in Hz at the given rpm
  (overlap <=> |fa - fb| <= tol_a + tol_b). The fundamental is always kept.
- For the 6205 at these speeds the rule keeps only BPFO, so OR score = z at BPFO (best band).
  On another bearing the same rule will automatically keep 2x/3xBPFO when they are clean.
- No new threshold; OR still competes with Normal's a-priori constant TAU = 3.
- IR/B/Normal logits are numerically identical to v1 on all 6 windows (checked); OR faults do not
  touch the IR/B templates (no OR line within tolerance of BSF, 2xBSF, 4xBSF, BPFI, BPFI+-1, 3xBPFI).

## Expected / measured on these cases
| # | true | logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | OR | 3.00 / 0.21 / 0.12 / 11.60 | OR |
| 1 | Normal | 3.00 / 0.07 / 0.13 / 0.04 | Normal |
| 2 | Normal | 3.00 / 0.12 / 0.18 / 0.41 | Normal |
| 3 | Normal | 3.00 / 0.13 / 0.33 / 0.22 | Normal |
| 4 | Normal | 3.00 / 0.17 / 0.30 / 0.13 | Normal |
| 5 | Normal | 3.00 / 0.24 / 0.07 / 0.48 | Normal |

6/6 expected (balanced accuracy 1.0); OR margin grows from 6.4 to 8.6 above TAU, healthy OR stays < 0.5.

## Trade-off / risks
- With a single line the OR detector relies on the BPFO fundamental; an OR fault whose fundamental is weak
  but 2xBPFO strong would be missed (accepted: in the load zone the fundamental is normally dominant, and
  removing the 3xBSF leak removes a concrete false-OR path for ball faults).
- An OR defect far outside the load zone (e.g. 12 o'clock) gives weak impacts; not addressed here.
