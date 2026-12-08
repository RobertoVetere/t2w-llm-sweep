# REASONING iter1

## What I observed
- Reading `t2w_base.HandNet`: `templates()` only defines the ball template ("B"). The harmonic layer
  `harm` has 3 outputs (IR, B, OR) but only row 1 (B) has weights; rows IR and OR are zero.
  So the IR and OR logits are always exactly 0 and can never beat the constant Normal logit
  (TAU = 3). v1 is structurally unable to report an inner-race (or outer-race) fault: the field
  miss is not a threshold problem, it is a missing detector. That also explains "never a false
  alarm": two of three detectors do not exist.
- On the 5 healthy windows v1 gives Normal 3.00, B 0.15-0.31, IR/OR 0.00 (report_v1.md). The
  healthy envelope spectra have z ~ 0 at all fault orders, so there is a wide margin under TAU.

## What I changed (iter1.py)
Everything of v1 is kept unchanged (filter bank, rectification, envelope, Fourier/z-score,
bin tolerance 1 % + 1 Hz, best-band max, Normal = TAU = 3, B template). Added, with all
frequencies from `fault_orders()`:
- **IR template**: BPFI (1.0), 2xBPFI (0.5), BPFI-1x and BPFI+1x (0.5 each). The inner race turns
  with the shaft through the load zone, so the impact train is amplitude-modulated at 1x and the
  envelope shows sidebands at BPFI +/- 1x; harmonics and sidebands are weaker than the carrier.
- **OR template**: BPFO (1.0), 2xBPFO (0.5). The outer race is stationary, no shaft sidebands.
  3xBPFO is deliberately left out because with this geometry 3xBPFO (10.75x) and 2xBPFI (10.83x)
  fall within the bin tolerance of each other; one fault would vote for the other.
- Weights normalised per class -> each fault score is a weighted mean of z-scores, compared to
  the same a-priori 3-sigma TAU, so the false-alarm logic is the same as v1's for every class.
- A line that falls outside the 5-600 Hz envelope grid (very high speed) is skipped instead of
  crashing, so the net transfers to other speeds/geometries.

## Checks (analysis scripts in `tools/`, nothing fed into the weights)
- Healthy cases: logits N 3.00, IR 0.05-0.26, B 0.15-0.31 (identical to v1), OR 0.06-0.40.
  All 5 stay Normal with a margin > 2.5 z.
- Synthetic sanity check (impacts ringing a 3.5 kHz resonance added to a healthy window): IR
  impacts at BPFI modulated at 1x -> IR wins when impact amplitude ~0.3 (background std 0.063);
  OR at BPFO -> OR wins; B at 2xBSF -> B wins (B logits identical to v1, so B behaviour preserved).
  No cross-class confusion in these tests.

## Expected result on the 5 cases
All 5 Normal (5/5), same as v1. The B logit is bit-identical to v1. The new IR detector would
have flagged the reported field event if its envelope showed BPFI lines with mean z > 3.
Limitation: an IR fault that is weak (mean z < 3) still goes to Normal; lowering TAU would trade
that for false alarms and there is no fault data here to justify it.
