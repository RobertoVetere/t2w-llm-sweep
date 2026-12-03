# REASONING_iter1

## Observed
- All 5 healthy windows were called SE (logit 2.2 to 3.1). Cause: with P = 1, SE searches the line f + f_r over
  f_r in [f(1-smax)/P, f/P], i.e. 112 to 120 Hz. The top of that range is the 2nd supply harmonic 2f
  (-15 to -22 dB), which the SE detector read as a huge eccentricity line. The BRB window was also called SE for the same reason.
- BRB (case 0): the BRB logit is -0.55, the same as the healthy windows (-0.2 to -1.6). The spectra are very noisy
  (floor about -44 dB, broad humps of -36 to -40 dB at 3 to 9 Hz from f in healthy windows too).
  Sideband score s (dB below the fundamental): BRB -36.7, healthy -37.5, -39.3, -41.4, -43.6, -44.9.
  The BRB window is only 0.8 dB above the best healthy one, so no threshold that has a physical justification separates them.
  I also looked at AM/PM demodulation (1 to 12 Hz) and the harmonics; none separates the classes without fitting to one example.
  With a 1 s Kaiser window (first null at 3.2 Hz) the 2sf sidebands at 50 to 75 % load (2.4 to 4 Hz) sit on the fundamental's skirt.

## Changed (SE detector only)
Candidate eccentricity lines f -+ f_r that fall within one resolution lobe (RES_BINS/T) of a supply harmonic k*f are
excluded; if none is left the logit is NO_INFO. Physics: a line inside a harmonic's lobe cannot be told from the harmonic
(harmonics are present in every healthy motor). For P = 1, f + f_r = (2-s) f, so it is unmeasurable for s < res/f in short
windows; for P >= 2, f -+ f_r are never integer multiples of f, so nothing changes (checked: synthetic 3-phase P=2
with an SE pair gives identical logits to the base; healthy synthetic is unchanged). No thresholds changed, nothing derived from the cases.
VU and BRB code are untouched.

## Expected on these cases
- 5 healthy (cases 1 to 5): Healthy (SE logit now -1.7 to -3.2, BRB -0.2 to -1.6).
- BRB (case 0): still Healthy (BRB -0.55). Not fixed: it needs a discriminating feature that these data do not
  support without overfitting. Expected 5/6 correct, balanced accuracy 0.5.
