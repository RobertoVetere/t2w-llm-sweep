# REASONING iter2

## What I observed
- iter1 was accepted with 6/6. Its IR margin over Normal was thin, though: IR score 3.84 against TAU = 3.
- iter1's IR template uses 2xBPFI. For the SKF 6205 geometry, 2xBPFI = 10.830 fr and 3xBPFO = 10.754 fr.
  They differ by 0.7 %, but the two gathering windows (1 % + 1 Hz each) overlap at every speed
  (e.g. 1750 rpm: 315.9 Hz vs 313.7 Hz, joint tolerance 8.3 Hz). So iter1 broke v1's own rule that
  template harmonics must not overlap. The effect is that a pure OR fault leaks into the IR score
  through its 3rd BPFO harmonic. On a synthetic BPFO impulse train, iter1's IR score was 1.1-1.9;
  OR still won, but this is a structural cross-talk path.
- On the real IR window (21 mils, 1730 rpm), z(2BPFI) was 3.8 in the 1-3 kHz band and only 0.8 in the
  3-6 kHz band. In the 3-6 kHz band, where BPFI is strongest (z = 4.8), the weak 2xBPFI term was pulling
  the score down.
- Healthy windows: z(BPFI) <= 0.4 in every band. The dominant line is the 4x shaft machine tone at about 116 Hz,
  which does not fall in any IR window.

## What I changed (`iter2.py`)
- I added a kinematic collision guard, computed at construction from `fault_orders()` and rpm. A
  secondary IR line (2xBPFI, BPFI-fr, BPFI+fr) is kept only if its window does not overlap the
  window of a line that the other fault classes produce strongly (k·BPFO and k·BSF, k = 1..4). The
  overlap test is |f1-f2| <= tol(f1)+tol(f2), using v1's own tolerance. The BPFI fundamental and 1x are never
  dropped. Colliding evidence is ambiguous, so it is removed instead of re-weighted.
- I renormalised the IR weights by the sum of the weights actually used (here W_TOT = 1.5 instead of 2.0), so the
  score stays on the z scale and the a-priori TAU = 3 still applies. No new thresholds were added.
- For this geometry only 2xBPFI is dropped. The sidebands BPFI±fr are kept. On a geometry where 2xBPFI
  does not collide, iter2 is the same as iter1.
- B and OR are unchanged: on all 6 cases their logits are bit-identical to v1 (checked with `eval2.py`).
- Consequence for false alarms: with no harmonic, a lone BPFI line now needs z >= 4.5 to alarm
  (it was 6 in iter1). With full shaft modulation it needs z >= 3. Healthy windows have z(BPFI) <= 0.4.

## Checks (`eval2.py`; synthetic signals used only as sanity checks, not for tuning)
- Synthetic OR train: IR score went from 1.1-1.9 in iter1 to 0.3-1.0 in iter2. OR logit is unchanged (about 8.3).
- Synthetic B train (2xBSF, cage-modulated): unchanged, B wins (about 4.8).
- Synthetic IR train (BPFI, shaft-modulated): IR score went from about 6.3 to 7.0-7.3.
- Noise: all logits are below 1.

## Expected result on these cases
| # | true | iter2 logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | IR | 3.00 / 4.85 / 1.09 / 0.03 | IR |
| 1-5 | Normal | 3.00 / <= 0.42 / <= 0.29 / <= 0.40 | Normal |

I expect 6/6 correct (balanced accuracy 1.0). The IR margin over Normal grows from 0.84 to 1.85 z-units.
