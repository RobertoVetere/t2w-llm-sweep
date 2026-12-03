# REASONING iter1

## Observations (analysis scripts `ana.py`, `test.py`; phase A, Kaiser beta 9.49, 4 s)
- f1 = 33.37 Hz in all six windows (inverter, below base frequency).
- The "peaks" at 0.975/0.982/1.018/1.025 f1 listed in `report_v1.md` are ±0.6 and ±0.85 Hz from f1, inside the
  Kaiser main lobe (first null 3.18 bins = 0.8 Hz at T = 4 s). They are window shoulder, not lines, and look the
  same in every case.
- Real lines:
  - BRB case: 31.89 / 34.86 Hz at -36 / -35 dB (±1.49 Hz), with second-order lines at ±2.98 Hz (-53 dB) and
    a line at f + f_r - 2sf = 64.51 Hz.
  - Healthy cases: one symmetric pair at ±1.13 to ±1.33 Hz, at -46 to -48 dB, and no line at ±1.49 Hz.
- Speed check: the eccentricity line f + f_r sits at 66.00 Hz in all cases. For P = 1 this gives
  s = (2f - 66.00)/f = 0.0224, so 2sf = 1.49 Hz. That matches the BRB pair exactly. The healthy pair is off that
  position (it looks like a load oscillation), and it is also 11 dB weaker.

## Change
1. **New BRB detector** (`brb_logit`). It looks for the classical twice-slip sidebands f(1 - 2s) and f(1 + 2s).
   - Slip is unknown, so it scans every 2sf from the smallest resolvable spacing up to 2·slip_max·f. The smallest
     spacing is RES_BINS/T (outside the fundamental's main lobe, the same rule as SE). slip_max is the base
     network's physical limit.
   - Score: the dB mean of the two sidebands. Both lines exist for a broken bar, and how the level splits between
     them depends on inertia (speed ripple). The dB mean is the robust measure.
   - Threshold: -42 dB. The Thomson/Bellini estimate for one broken bar is I_sb/I_1 ≈ n_b/(2R), which gives
     -32 to -42 dB for R = 20 to 60 bars. -42 dB is one bar in the largest practical cage and the top of
     Thomson's healthy/moderate band (-48 to -42 dB).
   - Both lines must also each be at least 10 dB above the local floor (FLOOR_MARGIN_DB). This rejects a single
     interharmonic paired with noise.
   - The logit is the margin in 6 dB units, like the other detectors. All frequencies come from the measured f0
     and from `machine`. Levels are relative to the fundamental, so the amplitude unit does not matter.
   - Both sidebands are positive-sequence, so the detector works the same on the space vector (3 phases) and on
     phase A alone.
2. **SE detector, phase-A-only path.** Found while testing with phase A only: the unchanged SE detector gave
   false SE on 3 of the 5 healthy windows (and on 4 of 5 with 2 s windows). The reason is that
   (f + f_r) - 2f = -(f - f_r). So whenever the lower SE line is too close to DC to resolve, the upper line is
   equally close to the 2f supply harmonic. That harmonic is visible in a single phase (the space vector
   suppresses it here). With C = 1, those offsets are now discarded instead of falling back to the upper line
   alone. The three-phase SE path, the VU path and the Healthy path are unchanged, so VU/SE behaviour on
   three-phase input is preserved exactly.

## Expected results
| input | BRB logit (case 0) | healthy BRB logits | prediction |
|---|---|---|---|
| 3 phases, 4 s | +1.07 (6.4 dB above threshold) | -0.80 to -0.89 (about 5 dB below) | 6/6 correct |
| phase A only, 4 s (any amplitude scale) | +1.07 | about -0.8 | 6/6 correct (before the SE fix: 3 false SE) |
| 2 s windows | +0.93 to +0.98 | | 6/6 correct |
| 1 s windows | | | 2sf = 1.5 Hz cannot be resolved (resolution 3.7 Hz), so BRB is missed |

On 1 s windows the BRB detector returns a below-threshold margin. That is a physical limit of the window length,
not a threshold choice.

The 5 dB margin on the healthy cases depends on the -42 dB threshold. For a motor with a weaker healthy rotor
asymmetry the margin is larger. A slip-consistency check (2sf versus the f + f_r line) would strengthen the
detector, but for P = 1 at this slip the f + f_r line is inside the main lobe of 2f, so I did not rely on it.
