# REASONING iter1

## What I observed
- Case 0 (3000 rpm, f1 = 50.19 Hz, P = 1) was called SE with logit +0.46. I traced the SE detector's argmax:
  candidate f_r = 50.10 Hz, so the "upper eccentricity line" was read at 100.29 Hz. That is the **2nd supply
  harmonic 2·f1 = 100.38 Hz** (−45.3 dB in the space-vector spectrum). The lower partner f − f_r ≈ 0.09 Hz is
  not resolvable from DC, so the detector used the upper line on its own, and −45.3 dB > −48 dB raised the alarm.
- The 2000-rpm cases had the same argmax (the 2f line at 66.75 Hz). They passed only because that line is weaker
  (−52 dB). With **phase A only**, cases 1, 2 and 5 also gave SE false alarms (logits +0.18, +0.01, +0.17),
  because the phase-A 2f line is stronger (−47 dB). This is the same bug.
- Cause: for a 2-pole machine (P = 1), f + f_r = (2 − s)·f. The search range ran up to s = 0, where this line sits
  exactly on 2f. Saturation, winding asymmetry and the inverter always put some 2f content in the current. When
  s·f is smaller than the Fourier resolution, that line cannot be told apart from an eccentricity line, so it
  carries no information about rotor position.
- BRB and VU behave normally (BRB ≤ −0.3, VU ≈ −5). The 2s·f sidebands sit 1.2–1.3 Hz from f1 at about −47 dB,
  which is below the −45 dB threshold.

## What I changed (SE detector only)
- I added `harmonic_clear(fl, f, res)`. A predicted line counts only if it is at least `RES_BINS/T` from every
  supply harmonic k·f1, k ≥ 0, where f1 is measured from the current. This is the same resolution test the
  network already used for the fundamental and, for the lower line, against DC. Now it is applied the same way to
  both lines and to all harmonic orders. No new constants or thresholds.
- If the upper line is not clear of a harmonic, that candidate f_r is dropped. The lower line alone (for P = 1,
  the near-DC line s·f) has no partner to confirm it and is dominated by load and sensor drift. If no candidate is
  left, SE = NO_INFO.
- I did not touch BRB, VU, the thresholds or the feature extraction. For P ≥ 2 the predicted lines never land on
  harmonics, so the output is bit-identical to the base network. I checked this on these signals with P = 2 and
  P = 3: the maximum difference is 0.

## Cost and limitation (physical, stated honestly)
For a 2-pole motor whose slip frequency s·f is below `RES_BINS/T` (0.92 Hz at 4 s, 3.7 Hz at 1 s), SE can no
longer be detected: the line cannot be resolved from 2f within that window. With 1-s windows this applies to
almost every P = 1 load point, so SE returns NO_INFO there. When the slip is resolvable, detection is unchanged.
On a synthetic check with P = 1, s = 3 % and SE lines at −40 dB, the logit is +1.33, the same as the base, for
both three-phase and phase A only. Synthetic BRB is still detected (+0.83), including from phase A alone.

## Expected result on these cases
All 6 Healthy. SE logits with three phases at 4 s are now −1.49 (case 0) and about −3.7 to −4.2 (cases 1–5).
I also checked every window length (1, 2 and 4 s) with three phases and with phase A only: 6/6 Healthy in each.
