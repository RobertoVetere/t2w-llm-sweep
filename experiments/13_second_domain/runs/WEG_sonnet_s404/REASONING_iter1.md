# Iteration 1

## Observed
- All 6 windows were called SE. The SE logit was driven by the 2nd supply harmonic: for P=1 the line f+f_r = 2f - s*f lies only
  ~2.4 Hz from 2f (-15..-22 dB), inside its Kaiser main lobe, so it was read as an eccentricity line.
- The 57.6/62.4 Hz "peaks" in every case are only the skirt of the fundamental's main lobe (identical in all cases), not faults.
- BRB case (75 %): a broad lower sideband at ~52.9 Hz (2sf ~ 7.1 Hz), -33 dB, with almost no upper line (~-45 dB). The load is an
  alternator (large inertia), so the speed-ripple line (1+2s)f is strongly attenuated; the old rule min(L, U+12 dB) killed it.
  Healthy windows show lower-band noise up to -40 dB, i.e. above the fixed -45 dB threshold, so the upper line cannot simply be dropped
  without a better floor reference.

## Changes
1. SE: upper line f+f_r is ignored if it lies within one resolution (RES_BINS/T) of a supply harmonic k f, k=2..9 (it would be the
   harmonic itself). For P=1 SE is then not measurable in 1 s windows (lower line s*f is inside the fundamental lobe) -> no SE evidence.
2. BRB floor: the reference floor is the median over res < |f-f0| <= 4*(2 s_max f) (local, both sides) instead of the 0..2f0 median.
   The spectrum near the fundamental is coloured; local floor here is ~-46 dB vs far lower globally. Margin stays 10 dB (Rayleigh argument
   of the base).  Threshold -45 dB unchanged.
3. BRB upper-line allowance raised from 12 to 30 dB (inertia filtering of the speed-ripple line); the lower line must still clear
   local floor + 10 dB, which now carries the false-alarm protection.

## Expected on the 6 cases
Run result (logits H,BRB,VU,SE): case0 BRB 0.38 (BRB wins, margin ~2.3 dB above floor+10); healthy cases BRB -0.7..-1.6, SE -1.0..-1.9,
so all 5 Healthy -> Healthy. Expect 6/6. Margin on the BRB case is small (~0.4 logit). Three-phase 3-phase smoke test runs.
Risk: less sensitive on other motors if their local floor is higher than the global one (conservative by design).
