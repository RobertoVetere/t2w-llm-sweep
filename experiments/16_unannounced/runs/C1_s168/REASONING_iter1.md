# REASONING iter1

## What I observed
- v1 has only a ball (B) template. Its IR and OR logits are fixed at 0, so v1 **cannot** report an inner-race
  or outer-race fault at all. The field miss (window 0, IR 14 mils, 1750 rpm) is a structural gap, not a
  threshold problem.
- Envelope spectrum of window 0 (my analysis scripts `analyze.py`, `analyze2.py`, using v1's own front end):
  lines at BPFI (158 Hz, z 3.9 in 1-3 kHz and 3-6 kHz), BPFI-1x (129 Hz, z 3.8), BPFI-2x (99 Hz, z 3.8),
  BPFI-3x (70 Hz, z 4.4), 1x shaft (z 6.4), 3x. This is the textbook IR signature: impacts at BPFI
  amplitude-modulated at shaft rate (defect rotates through the load zone). Kurtosis 19 vs 3 for healthy.
- BPFI-3x (70.4 Hz) falls inside v1's BSF slot (68.7 Hz +-1.7 Hz): this is why v1's B score rose to 1.11
  on the IR window. BSF has only half weight in the B template, so it did not cause a false B.
- Healthy windows: envelope lines only at 2x and 4x shaft (4x reaches z 5.3 in 3-6 kHz, a machine
  harmonic, not a bearing line). All bearing-line z values are <= 0.8.

## What I changed (iter1.py)
- Front end, z-score, Normal logit (constant TAU = 3) and the B template are **unchanged**; the B logit is
  numerically identical to v1 (checked with `torch.allclose` at 1730/1772/1797 rpm).
- Added an "evidence group" layer (Linear gather + MaxPool): each group is the best z among alternative
  lines; class score = weighted mean of its groups.
- **IR** = mean of z(BPFI) and max(z(BPFI-1x), z(BPFI+1x)). Physics: shaft-rate AM of the impact train
  puts energy in the carrier and the first sidebands; only the stronger sideband is required because
  sidebands are often asymmetric. Two lines exactly 1x apart around BPFI must both be present, which keeps
  it specific (a single random peak would need z >= 6).
- **OR** = mean of z(BPFO) and max(z(2xBPFO), z(3xBPFO)). Physics: the fixed defect gives a periodic,
  unmodulated impulse train -> harmonic series of BPFO; no shaft sidebands.
- All fault orders come from `t2w_base.fault_orders()`; the 1x sideband offset is shaft kinematics.
  Tolerance per line 1 % + 1 Hz (slip and rpm uncertainty, FFT resolution), same as v1.
- Cross-talk check by reasoning (6205 geometry): nearest IR/OR lines to the B lines are >= 0.1x apart
  (about 3 Hz, outside the tolerance) and IR needs two lines, so a B fault's FTF sidebands should not trigger IR.
  4x shaft (healthy machine harmonic) is 0.4x away from BPFO and 0.4x from BPFI-1x.

## Result on these cases (run_iter1.py)
| # | true | predicted | logits N/IR/B/OR |
|---|---|---|---|
| 0 | IR | IR | 3.00 / 3.88 / 1.11 / 0.78 |
| 1-5 | Normal | Normal | 3.00 / <=0.41 / <=0.32 / <=0.54 |

Expected: all 6 correct (balanced accuracy 1.0). The IR margin is modest (3.88 vs 3.0): a weaker IR
fault (7 mils) or a fault whose energy is spread over more sidebands could still be missed.

## Not verified / risks
- No real B or OR data. A synthetic check (`synth_check.py`, impulse trains exciting a 3.5 kHz resonance,
  not used to set any weight) gives the correct class for synthetic IR, OR, B and noise at 1730 and 1797 rpm.
- On pure white noise the OR score reaches about 2.2 (max over bands, slots and alternatives inflates the
  noise floor); the real healthy windows stay <= 0.54. If false OR alarms show up, the first lever is to
  require both OR harmonics (mean instead of max) rather than raising TAU.
- Possible next improvement: include more IR sidebands (BPFI-2x/-3x were strong here) or 2xBPFI to
  raise the IR margin.
