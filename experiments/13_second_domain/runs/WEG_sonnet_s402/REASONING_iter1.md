# Iteration 1

## Observed
- All 6 windows were called SE. The SE detector's offset range for P=1 is f_r in [f(1-smax), f] = 56..60 Hz, so the
  upper line f+f_r reaches 2f. The 2nd supply harmonic (-15..-22 dB, present in every case) was read as an
  eccentricity line. Under load f+f_r = 2f - sf lies 2.4 Hz from 2f, inside its Kaiser lobe (3.7 Hz), so it cannot be
  resolved from the harmonic.
- BRB: the 5 healthy windows have many lines at -38..-44 dB around f (floor median -41..-47 dB), so the
  two-sided pair test (lower AND upper within 12 dB) and a 10 dB floor margin never fire. In the BRB window there is a
  lower line at 52.8 Hz (offset 6.9 Hz, -36.3 dB), with no upper partner (67 Hz: -51 dB; alternator inertia
  smooths the speed ripple that creates the upper line). Healthy windows have at most -40.6 dB on the lower side
  in the physically allowed 2sf range (3.7..7.6 Hz) and 0..9.7 dB above their floor; BRB is 9.7 dB above floor.

## Changes (iter1.py)
1. SE: candidate lines f -+ f_r that fall within one resolution lobe of any harmonic k f (k>=2) are excluded
   (harmonics are in every healthy motor, not eccentricity evidence). If no measurable offset remains the SE logit is
   NO_INFO (-100). This is general: it only removes the ambiguity that exists for P=1 (and for other P where
   f_r multiples hit k f). Frequencies come from f0 and machine only.
2. BRB: the lower sideband (1-2s)f alone is scored (upper no longer required, since it depends on inertia); the floor
   gate for the single-sided search is 8 dB (comment gives the extreme-value argument; two-sided search over ~100 bins
   used 10 dB). Absolute threshold -45 dB unchanged. Works for C=1 and C=3 as before (same code path).
   Honest note: 8 dB is chosen by inspection between healthy cases (max 6.0 dB over floor) and the BRB case (9.7 dB);
   margin is thin.

## Expected on these cases (logits Healthy, BRB, VU, SE)
case0 BRB: BRB +0.33 > 0 -> correct. Cases 1-5 Healthy: BRB logits -1.5, -0.5, -0.9, -1.2, -0.2; SE negative -> correct
(expect 6/6, case 5 and case 0 are within ~1 dB of their gates, so fragile).
Sanity: a synthetic clean 3-phase 50 Hz, P=2 window gives Healthy.
