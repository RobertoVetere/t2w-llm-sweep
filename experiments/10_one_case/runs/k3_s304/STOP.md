# STOP (iteration 2)

iter1 already classifies all 8 cases correctly (balanced accuracy 1.00, accepted). I looked for a further change
backed by a physical argument and did not find one I can defend. The one real flaw I found (below) cannot be fixed
in this iteration without either losing window 2 or re-tuning thresholds on these cases.

## What I checked (scripts `analysis_it2_*.py`, synthetic and network-internal analysis only)

### 1. Per-band excess kurtosis of the band-passed signal (`analysis_it2_bands.py`)

| # | class | 1-3k | 3-6k | 6-10k | 10-16k | 16-22k |
|---|---|---|---|---|---|---|
| 0 | B 21 | 6.41 | 4.97 | -0.21 | 1.51 | 1.79 |
| 1 | B 14 | 9.16 | 7.23 | -0.87 | 0.97 | 1.09 |
| 2 | B 7  | 0.49 | -0.07 | -1.25 | **2.91** | 0.18 |
| 3-7 | Normal | -0.1..0.48 | -0.21..0.2 | -1.33 | 0.41..0.56 | 0.02..0.33 |

- The 6-10 kHz band has excess kurtosis of about -1.3 in every window. That is close to a pure sinusoid (-1.5),
  so a strong tone dominates this band. This band is blind to impulsiveness on this machine, but that is harmless.
- The healthy 10-16 kHz background sits at excess 0.4-0.56. Iter1's threshold of K_THR = 1 still clears it.

### 2. Cepstral pre-whitening before the kurtosis (`analysis_it2_cpw.py`), rejected
Pre-whitening (keep the phase, set the magnitude to 1) is the textbook way to remove tones and expose impacts. On
white noise it gives a clean null (max excess about 0.18). However, it destroys window 2's only evidence: its 10-16 kHz
excess kurtosis drops from 2.91 to 0.26. The weak 7-mil impacts are only visible because they stand above a quiet
band, and whitening raises that band's noise floor to the same level as everywhere else. Rejected.

### 3. Envelope-spectrum peaks (`analysis_it2_env.py`)
No ball window shows a BSF, 2xBSF or FTF-family line. The strongest peaks are near BPFO (3.43-3.60x), 2x and 4x
shaft, and unrelated orders. Nothing new can be added to the ball template from physics.

### 4. Gain dependence of v1's line scores (`analysis_it2_scale.py`, `analysis_it2_norm.py`): the flaw I found
v1 z-scores the envelope spectrum with `LayerNorm(eps=1e-5)`. At the amplitude of these signals (overall RMS about
0.06-0.2), the variance of the envelope spectrum is not much larger than eps. The z-scores are therefore compressed,
and they depend on the absolute signal level. When the same windows are multiplied by a constant:

| input x | win 2 logits N/IR/B/OR | healthy OR logit range |
|---|---|---|
| 0.1x | 3.00/0.08/3.48/0.29 (B) | 0.02-0.06 |
| 1x (as given) | 3.00/0.59/3.48/2.21 (B) | 0.24-0.54 |
| 9.81x (g -> m/s^2) | 3.00/0.93/3.00/3.48 (**OR**) | 0.86-2.13 |
| 1000x (eps negligible) | 3.00/0.94/2.98/3.50 (**OR**) | 1.17-2.31 |

The physically correct, gain-invariant behaviour is the eps -> 0 limit. I tested this by normalising each band
envelope by its own mean. In that limit, window 2 has a real but weak outer-race pattern in 3-6 kHz (mean z of
BPFO and 2xBPFO = 3.5). Iter1's explaining-away rule then gives OR = 3.50 against B = 2.98, so window 2 becomes **wrong**.
Making the rule per band (a race line only explains impulsiveness in its own band) only reaches B = 3.48 against
OR = 3.50. It is still wrong, and that rule is also physically doubtful. A masked race fault often shows its envelope
line in one band and its peak kurtosis at a different resonance.

So the obvious physical fix (unit independence) changes the result on these cases. Any constant I added to win
window 2 back would be chosen by looking at this window. That is case-fitting, not reasoning. I am therefore not
making the change in this iteration.

## Recommendation for later iterations / the operator
- **Treat the input unit as part of the network's contract: acceleration in g, as in these recordings.** On machines
  where the data are logged in m/s^2, or with a different sensor gain, the IR/OR line scores will move (see the table).
  Converting to g before inference keeps v1/iter1 in the regime where they were checked.
- A proper gain-invariant redesign needs IR/OR examples to re-check the alarm level TAU in true z units. In those
  units the healthy OR score already reaches 2.3, so the margin to TAU = 3 is smaller than it looks now. This needs
  data on the race classes, which this case set does not have.

## Expected result on these cases
No change: iter1 stands, with 8/8 correct. Window 2 remains the fragile one (B 3.48 against N 3.00). It also depends on
the input staying in g units.
