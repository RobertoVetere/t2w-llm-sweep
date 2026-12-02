# iter1 reasoning

## Observed
- v1 never outputs IR (constant -10). The IR window (kurtosis 14 vs ~2.9 healthy) shows in the envelope spectrum
  (bands 1-3 kHz and 3-6 kHz) a comb: peaks at 1x, 2x, 3x shaft and at BPFI (5.41x) with lower sidebands
  BPFI-1x (4.41), BPFI-2x (3.41), BPFI-3x (2.41, which v1's BSF slot partly picks up: B logit 1.3), BPFI-4x (1.41).
  This is the textbook inner-race signature: the defect rotates with the shaft and passes through the load zone once
  per turn, so BPFI is amplitude-modulated at the shaft frequency.
- Healthy windows have z < ~1.5 at all these lines.

## Changed
- New `iter1.py` (`Net(rpm)`), same architecture as v1; only an IR template added. Fault orders come from
  `t2w_base.fault_orders()` (BPFI) and shaft speed; nothing hard-coded.
- IR template: lines at (BPFI + j) x shaft speed, j in {-2,-1,0,+1}. Fed through the existing gather/slot-max
  (same +-1% +1 Hz tolerance) and combined with Stouffer weights 1/sqrt(n) (n=4 independent unit-variance noise
  z-scores sum to variance n; this keeps noise at ~1, so the same TAU=3 threshold used for Normal applies).
  Max over bands as for other classes. The IR logit = this score; Normal logit stays at TAU.
- Choice of the sideband set was made by inspecting the IR window (-2..+1 span; +1 added for physical symmetry of the
  modulation, -3/-4 omitted since they collide with BSF/other orders). This is a stated inspection-based choice, not a search.
- B and OR paths untouched, so their behaviour is identical to v1 (verified: logits B/OR identical on all 6 cases).

## Expected on these cases
- IR window: IR logit 6.35 vs Normal 3.0, B 1.3 -> correct.
- 5 healthy windows: IR logit 0.13-0.46 < 3 -> remain Normal. Noise simulations at 1730 and 1797 rpm: max IR 0.4.
- Expected 6/6. Risk: the single IR example fits the sideband choice; a B fault with strong shaft-modulated components
  or IR at other loads might give weaker sidebands.
