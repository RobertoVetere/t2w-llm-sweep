# REASONING iter2

## What I observed (scripts an6.py, an7.py, an8.py, test4.py, test5.py in this directory)
iter1 scored 8/8, but its ball detector does not measure what it claims to measure.

- iter1 compares the residual (non-shaft, non-race) envelope modulation of a band with that of **white** Gaussian
  noise through the same filter. For stationary Gaussian vibration the envelope spectrum is roughly the
  autocorrelation of the signal's own power spectrum inside the band. So the reference depends on the **spectral
  colour** (housing resonances), not only on whether impacts are present.
- Effective bandwidth of the 1-3 kHz band (Welch, an7.py): ball windows 525-578 Hz, healthy windows 800-912 Hz.
  The ball windows simply have a narrower resonance. That alone raises the white-referenced index by about 1.3x.
  Healthy band 6-10 kHz (one sharp peak at 8.4 kHz, B_eff 55 Hz) gives 0.3, well *below* Gaussian, for the same
  reason in the other direction.
- Phase-randomised surrogates keep the window's exact power spectrum but make it stationary Gaussian (an6.py).
  Relative to them, ball windows 0 and 2 have residual modulation of 1.05 and 0.98. That is indistinguishable from
  healthy windows (0.96-1.15). Only window 1 (14 mil) is truly modulated/impulsive (2.5).
- Fine-band kurtosis (an8.py) agrees. Window 0 is Gaussian in every 500 Hz band from 1 to 6 kHz (max 0.31; the
  Gaussian null max is ~0.4). Window 2 is only mildly impulsive (max 2.9), and healthy window 7 already reaches 1.8.
  Window 1 reaches 15.
- Consequence for transfer (test4.py): I made synthetic healthy machines (Gaussian noise through one structural
  resonance of Q 15-80 at 1.5-8 kHz, plus shaft-synchronous AM). iter1 calls 58-60 of every 60 windows "B" for each
  resonance (418 of 420 in total). On a new machine, iter1 would raise ball alarms based on the shape of the housing.

## What I changed (`iter2.py`)
1. **Null = same-spectrum Gaussian surrogate instead of white noise.** In `forward`, the window is rFFT'd, its
   amplitude spectrum is kept, and NS=4 fixed random phase sets are applied (seeded random numbers, not data). The
   result is iFFT'd and passed through exactly the same band filters / envelope / residual mask. The feature is
   `mi(x) / mean(mi(surrogates))`. It equals 1 for any stationary vibration whatever its resonances or tones, and
   exceeds 1 only when the signal's phase structure (impacts, intermittent contact) modulates the envelope. This is
   the standard surrogate-data test for non-linearity/cyclostationarity.
2. **Threshold re-derived for the new null:** across coloured Gaussian nulls the max-over-bands ratio has mean
   ~1.13 and std up to 0.09 (narrowest resonance, Q=60). `S_TH = 1.13 + 5*0.09 = 1.58` is a 5-sigma test against the
   worst case. The white-noise reference buffer of iter1 is removed.
3. Unchanged from iter1: v1 logits, mask of shaft harmonics / k*BPFO / k*BPFI / BPFI+-1x (all from `fault_orders()`),
   -20 dB band floor, ball logit = max(v1 B, TAU + min(s - S_TH, 0.5)).

## IR / OR preservation and checks
- Synthetic race faults (test5.py: OR and IR impulse trains, 6 amplitudes x 3 jitters, random rpm): 36 of 36 decisions
  are identical to v1.
- Coloured healthy Gaussian (7 spectra x 60 windows): 1 false alarm out of 420 at the old 1.45 trial threshold,
  0 at 1.58. iter1 had 418 false alarms out of 420.
- Synthetic irregular ball (random amplitude, cage modulation): iter2 detects every case v1 already detects, plus one
  where v1 missed it.

## Expected result on these 8 cases (verified by running iter2)
| # | true | iter2 | s (surrogate) | note |
|---|---|---|---|---|
| 0 | B | Normal | 1.05 | no impulsiveness/modulation beyond Gaussian; not detectable by envelope physics |
| 1 | B | **B** (3.50) | 2.52 | genuinely impulsive (kurtosis up to 15) |
| 2 | B | OR (3.07, v1 unchanged) | 0.98 | weak BPFO-like line at v1's noise ceiling; no ball evidence |
| 3-7 | Normal | Normal | 0.96-1.15 | B logits 2.38-2.57 |

Balanced accuracy on these cases: 0.67 (Normal 5/5, B 1/3), down from iter1's 1.00. This is deliberate. iter1's
correct calls on windows 0 and 2 came from a narrower 1-3 kHz resonance, a property that also matches healthy
machines and would not transfer. The only remaining ball evidence for windows 0 and 2 is a large redistribution of
energy (+15-20 dB in 2-3 kHz relative to the healthy windows). Using it would need a baseline of the same machine
or an absolute level threshold, and I found no machine-independent physical argument for either.
