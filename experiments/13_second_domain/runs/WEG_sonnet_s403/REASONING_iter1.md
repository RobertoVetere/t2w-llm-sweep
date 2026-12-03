# Iteration 1

## Observed
All 6 windows were classified SE (logit 2.2-3.8). The BRB logit of the BRB case was already positive (+0.69) and the healthy
BRB logits were negative (-0.8 .. -2.4), so BRB detection was fine; the SE detector was the culprit.
With P = 1, f_r = f(1-s) ~ 57.6 Hz. SE looks at f +- f_r, i.e. at s f ~ 2.4 Hz (inside the fundamental's main lobe, not
measurable) and at (2-s) f ~ 117.6 Hz. The upper line is read with a +-0.25/T max-pool and the code fell back to the upper
line alone when the lower one was unmeasurable. That pooled window reaches the 2nd supply harmonic at 120 Hz (-18..-22 dB,
present in every window), 25-30 dB above the SE threshold -> constant false SE.

## Changed (se_logit only)
- Candidate offsets whose lower or upper line lies within one resolution lobe (RES_BINS/T) of a supply harmonic k f (k>=2) are
  excluded: such a line cannot be told from the harmonic.
- Both lines of the pair must now be measurable (the AM/PM modulation gives equal lines on both sides, so requiring both
  removes the "upper line alone" fallback that read the harmonic). If no valid offset exists the SE logit is NO_INFO.
Frequencies still come from f0 (measured) and machine; no new constants. BRB, VU, Healthy, features untouched, so other
motors (three-phase, P>=2, where f +- f_r is far from harmonics and both lines are measurable) behave as before.

## Expected
All 6 cases correct: BRB case -> BRB (+0.69 vs 0, SE now about -1.2), the 5 healthy -> Healthy (BRB -0.78..-2.4, SE -1.0..-2.0).
The BRB margin is small (~4 dB over threshold); no BRB change made since healthy cases are clean and I have no basis to
move the threshold other than these cases.
