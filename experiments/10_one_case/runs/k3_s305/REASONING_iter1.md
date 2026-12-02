# REASONING iter1

## What I observed (analysis scripts run on the 8 cases, nothing copied into weights)
- v1 outputs Normal for all 3 ball-fault windows (21 mils). Its B score (max 2.07) never reaches TAU = 3.
- Envelope spectra of the ball windows do contain BSF-family lines, but they are weak (z ~ 3-4 at best)
  and shifted ~4 % below the kinematic value (2.26x instead of 2.357x, 4.5-4.8x instead of 4.71x), plus
  cage (FTF) and 1x lines. This is the textbook ball-fault picture: the ball slips, spins, and goes in and
  out of the load zone at cage speed, so its impacts are not cleanly periodic at BSF. v1's 1 % tolerance
  misses the shifted lines, and widening it would just pick up noise maxima (z ~ 3 is too marginal).
- The impacts are, however, unmistakable in the time domain. Excess kurtosis of the band-passed signal
  (same 5 bands as v1):
  - Normal windows: -1.3 ... 0.65 in every band (the -1.3 in 6-10 kHz is a steady tone, not impacts).
  - Ball windows: 3.3 ... 325; 2nd-largest band value >= 7.97 in all three.

## What I changed
`iter1.py` wraps v1 unchanged (`HandNet`, all fault frequencies from `fault_orders()`), and adds a
"ball fault by exclusion" path:
1. Band kurtosis `k_b = E[y^4]/E[y^2]^2 - 3` on v1's own filter-bank outputs.
2. `k2` = 2nd-largest band kurtosis: an impact is broadband, so it must show in at least two bands; a single
   glitchy, nearly empty band cannot trigger.
3. `g = clamp((k2 - 1)/(3 - 1), 0, 1)`. Thresholds are the classic kurtosis alarm levels (raw 4 = damage
   starting, raw 6 = clearly impulsive). K_LO = 1 is ~9 sigma above Gaussian for the estimator noise
   sqrt(24/(2WT)) of the narrowest band.
4. `b_excl = min(TAU + DELTA(2g - 1), 2 TAU - u)`, with `u = max(score_IR, score_OR)` and DELTA = 1 z-unit.
   - Healthy (g = 0): b_excl = TAU - 1, strictly below Normal, so no new false alarms.
   - Impulsive with no race periodicity: b_excl = TAU + 1, so B wins.
   - If v1 already sees a race fault (u > TAU), `2 TAU - u < u`, so the race logit always stays above the
     ball path. **v1's IR and OR decisions are unchanged.** Periodic race evidence explains the impacts.
5. Final B logit = max(v1 B score, b_excl). Normal stays at the constant TAU; IR and OR logits are v1's.

Nothing depends on absolute amplitude or on the machine's speed: kurtosis has no units, and fault
frequencies still scale with `rpm` and geometry.

## Checks
- Synthetic IR (BPFI) and OR (BPFO) impact trains at 4 amplitudes: v1 and iter1 predictions are the same
  (IR and OR every time).
- Known side effect: an IR or OR fault that v1 *missed* (u < TAU) but that is impulsive will now be called B
  instead of Normal. It was wrong before too, but now it raises an alarm. If race faults with weak
  periodicity show up, the next step is a slip-tolerant race template, not a change to this path.

## Expected result on these cases
All 8 correct: windows 0-2 give B (logit 4.0 against Normal 3.0), windows 3-7 give Normal (B logit 2.0).
Balanced accuracy is 1.0, compared with 0.5 for v1.
