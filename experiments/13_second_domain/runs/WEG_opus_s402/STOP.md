# STOP (iteration 2): no further change with a physical justification

## Status
`iter1.py` classifies all 6 windows correctly (balanced accuracy 1.00, report_iter1.md). I re-ran it and got
the same logits: BRB case 0 → BRB (+0.18), healthy cases 1–5 → Healthy (BRB −0.35 … −1.67, SE −1.1 … −2.3).

## What I checked this iteration
1. **What the "noise" is.** After removing the fundamental and its harmonics, the residual of every window is
   Gaussian (kurtosis 2.8–3.3, peak/rms 3.2–4.3, no spikes or clipping). Its rms is about the same absolute size
   (0.36–0.45) at 50 % and 75 % load while the current changes, so it is **additive sensor noise**, not a
   motor component. It is white: the floor is −35 … −40 dB relative to the fundamental from 200 Hz up to
   1.5 kHz, just as it is around f. Quantisation (step 0.003) is far too small to cause it. There are no slot
   harmonics or other speed lines above the noise. No filtering (median, outlier rejection, demodulation) can
   take additive white Gaussian noise out of a band it shares with the fault lines.
2. **Narrower main lobe (lower Kaiser β).** Since the floor is −40 dB, the −70 dB sidelobe design is more than
   needed here, and a narrower lobe could resolve 2sf at the slip expected at 75 % load (s ≈ 0.75·0.042 →
   2sf ≈ 3.8 Hz). I looked at β = 6 (lobe ±2.2 bins). At (1 ∓ 2s)f for s ≈ 0.03 the BRB window is no
   higher than the healthy 75 % windows (−47/−43 dB against −42/−42 dB). The only thing that marks case 0 is
   the lone line at 52.75 Hz (−36 dB) that iter1 already uses. A narrower lobe would add nothing on these
   cases. It would also raise fundamental leakage on clean long-window three-phase motors, where the −70 dB
   design is needed. The ENBW gain (about 0.8 dB) is too small to matter.
3. **Slip consistency.** For P = 1, the only speed line that would fix the slip is f − f_r = s·f ≈ 2 Hz, which
   cannot be resolved at T = 1 s, and f + f_r sits on the 2nd harmonic. No rotor slot harmonics appear above
   the noise. So the current cannot give the slip, and the BRB search cannot be narrowed to the true 2sf on
   physical grounds.

## Why I stop
- The decision on this motor is limited by additive white sensor noise. Case 0's lower sideband is about
  10 dB above the median floor. The healthy windows reach up to 6.8 dB in the same search. iter1's
  false-alarm gate sits between the two, and it was derived from Rayleigh statistics (PFA = 1 %), not
  chosen from the cases.
- Every other change I considered would only shift thresholds inside that ~3 dB gap. That is fitting noise
  on 6 windows, not physics. It would also risk the long-window three-phase motors whose behaviour iter1
  keeps unchanged (the floor margin is capped at the old 10 dB, the harmonic-clearance rule does not
  apply to positive-sequence space-vector spectra, and P ≥ 2 decisions are the same as v1).

## Honest caveat
The case-0 BRB call is weak evidence. Its upper partner (1 + 2s)f is absent (−53 dB), and its implied slip
(0.056) is high for a 75 % load setting. If more BRB windows from this motor are missed, the fix is more
signal per decision, not a new rule: longer windows (2–4 s make 2sf resolvable and give 3–6 dB more
line-to-noise ratio), averaging several start-ups, or a lower-noise current sensor.

Expected result on these cases with the current network (iter1.py, unchanged): 6/6.
