# STOP (iteration 2): no further change with a physical justification

`iter1.py` stays the current network. It classifies all 6 WEG windows correctly (balanced accuracy 1.0, accepted).
Its synthetic preservation checks still pass: H, BRB, VU and SE in 1- and 3-phase, 1 to 4 s, 30/50/60 Hz, P = 1 to 4
(`an/synth.py`, re-run this iteration). Case 0 is the only BRB, and it is detected 0.48 dB above the noise gate
(logit +0.08). I looked for a change that would make that detection more robust on physical grounds. None of the
candidates held up. Analysis scripts are in `an2/`.

## Candidates examined and rejected

1. **Second-order BRB family (1 ± 4s)f as extra evidence** (`an2/b1.py`, `an2/b2.py`). Case 0 does show a pair at
   ±7.1 Hz, about twice its ±3.6 Hz first pair, as the 2ks family predicts. But healthy case 5 shows the same pattern at
   the same level: lines at −3.25/+3.49 Hz and −6.66/+6.91 Hz, at −38 to −43 dB. That is either inherent cage
   asymmetry or load-torque ripple from the alternator. A four-line score on the residual spectrum gives +5.8 dB above
   the floor for both case 0 and case 5. The extra lines add no separation at this noise level (floor about −43 to
   −48 dB per bin). They only add search trials, so I rejected the idea.
2. **Harmonic-related BRB lines** around 5f and 7f, and **rotor slot harmonics** to estimate the slip (`an2/b3.py`).
   The spectrum above 200 Hz is broadband noise at −33 to −40 dB per bin. Above that floor it contains only supply
   harmonics, and none of these lines stand out. The slot number R is unknown, and with a 2-pole rotor and 1 s of data
   the integer ambiguity in R cannot be resolved. So the slip cannot be measured from the current here. The other
   rotation-related lines (s·f and 2f − s·f) also lie inside resolution cells of the fundamental and the 2nd harmonic.
3. **Correcting the noise gate for the uncertainty of the median floor** (the open point from iter1). I measured the
   detector's false-alarm rate with the network itself on white noise plus a sinusoid (`an2/mc_q.py`, `an2/mc_q4.py`).
   It is 6.4 % at 1 s and 6.9 % at 4 s, against 5 % by design. The empirical 95th percentiles are 7.23 dB and 7.99 dB,
   against gates of 7.01 dB and 7.84 dB, so the gate is 0.15 to 0.22 dB too low. I wrote an exact correction: the
   Bonferroni tail averaged over the order-statistic distribution of the sample median of n Exp(1) bins
   (`an2/gate_formula.py`). With n = W·T it gives 7.98 dB at 4 s, which matches. At 1 s it gives 7.48 dB, 0.25 dB above
   what was measured. With n = W·T/1.94 (Hann power-correlation width) it is worse at both lengths. So no
   parameter-free formula reproduces the observed calibration at both window lengths. Adopting the n = W·T version would
   overshoot at 1 s by more than the error it fixes, and it would cut case 0's margin to about 0 dB. Taking the
   correction straight from the Monte Carlo would be a tuned number with no physical derivation. In both cases the
   residual error is a 1–2 % false-alarm excess, which is within the per-window significance level and much smaller
   than the effect of real coloured load noise. I did not change the gate.

## Why stopping is the right call
At 1 s, single phase, with a broadband floor of about −45 dB per bin and alternator load ripple, a one-bar fault
(pair level −35.5 dB) is only about 7.5 dB above the floor. The best healthy window reaches 5.1 dB above it. iter1
already uses the physically available evidence correctly: the fundamental-subtracted spectrum, the (L+U)/2 pair score,
the local floor, and the Rayleigh-derived gate. It separates these cases without any parameter chosen from them. Any
further change I could make would be a re-tuning of the gate or of the search, not new physics. More reliable
detection on this motor needs more data per decision: longer steady windows, more phases, or voting across successive
start-ups. That would need different inputs, not different weights.

## Expected result on the 6 cases (unchanged, iter1)
| case | true | predicted |
|---|---|---|
| 0 | BRB | BRB (marginal, +0.48 dB) |
| 1–5 | Healthy | Healthy |
