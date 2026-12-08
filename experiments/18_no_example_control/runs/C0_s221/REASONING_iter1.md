# REASONING — iteration 1

## What I observed
- v1 gets the 5 healthy windows right, but every fault score is tiny (0.05-0.6) and the
  report says the "mean max z" in the 10-22 kHz bands is 0.0-0.1. A z-score over 595 bins cannot
  have a maximum of 0.1 unless the normalisation is broken.
- Cause (checked with `an2.py`): `nn.LayerNorm` has `eps = 1e-5`, but the variance of the envelope
  spectrum is 4e-7..2e-6 in 1-10 kHz and ~1e-9 in 10-22 kHz. The "z-score" is really
  `(m - mean) / sqrt(var + 1e-5)`, so it is compressed by about x0.3 (1-3 kHz), x0.12 (6-10 kHz)
  and x0.01 (10-22 kHz). To pass TAU = 3, a fault line needed a true z of ~10 in the best band and
  hundreds in the high bands. This is why v1 has never raised a false alarm, and also why a weak
  fault is missed. Ball faults are the weakest and least regular of the three (the defect only
  hits when it is in the contact zone; the ball spin axis wanders), so they are the first to fall
  below such a high threshold.
- With a correct z-score (`an3.py`) the healthy spectra have strong shaft harmonics (z 6-13 at
  1x, 2x, 4x...) and noise up to z ~3-4 at individual fault slots. Lines that sit next to shaft
  harmonics (3xBSF ~ 7x, 4xBSF-FTF ~ 9x, BSF-FTF ~ 2x) light up in healthy data and must not be used.
- v1's ball template averages 2xBSF, 4xBSF and BSF (weights 1, 1, 0.5): when the defect only
  produces one of the two families, the missing lines (z <= 0) dilute the real one by 2.5x.

## What I changed and why
1. **Scale-invariant envelope + real z-score.** Each band envelope is divided by its own mean
   (dimensionless modulation spectrum: independent of sensor gain and band energy, which matters
   when moving the net to other machines) and LayerNorm `eps` is 1e-14 (only protects a dead channel).
2. **TAU from extreme-value theory, not chosen by hand.** With true z-scores, the threshold is the
   expected largest noise bin of a Rayleigh-distributed spectrum over all bands x bins
   (5 x 595): `TAU = (sqrt(2 ln N) - sqrt(pi/2)) / sqrt(2 - pi/2) = 4.19`. Template averaging over
   >= 2 lines further lowers noise, so a healthy machine should stay below it. Effective sensitivity
   rises ~2.5x in 1-3 kHz, ~6x in 6-10 kHz and ~100x in 10-22 kHz compared with v1.
3. **Ball class = max of two physical hypotheses**, each a mean of two lines:
   (a) defect strikes both races -> 2xBSF, 4xBSF; (b) defect strikes one race -> BSF, 2xBSF.
   Tolerance for ball lines 2 % + 1 Hz (ball spin slip), race lines keep 1 % + 1 Hz.
   Lines close to shaft harmonics are excluded (see templates() docstring).
4. **IR and OR templates, filter bank, envelope and Fourier stages unchanged.** Their scores change
   only through the corrected z-score (same ordering inside a band; more sensitive overall).
   All fault frequencies come from `t2w_base.fault_orders()`.

## Expected results on these cases
- All 5 healthy windows -> Normal (checked: fault scores 0.5-2.8, below TAU 4.19; the highest is OR
  2.79 in window 2, a margin of 1.4).
- Sanity check on a synthetic impulse train (not used for any weight): a weak 2xBSF impact train added
  to healthy window 0 gives B = 7.8 with iter1 vs 3.4 (barely) with v1; same for OR (6.8 vs 3.35),
  IR 4.0 vs 2.2 (IR synthetic without load-zone sidebands, so only 2 of 4 lines present).

## Risks / not verifiable here
- No real fault windows: the margin on healthy data is 1.4 z-units on 5 windows only; a machine
  with strong non-bearing modulation close to a fault line (e.g. gear mesh, belt) could now raise a
  false alarm that v1 would have hidden. If that appears, the fix is to exclude shaft-harmonic
  neighbourhoods from the z-score statistics, not to raise TAU back.
- IR vs OR vs B decisions on real faults are expected to be preserved (same lines), but with the
  higher sensitivity a strong IR fault could raise B slightly; IR's own score will be far larger.
