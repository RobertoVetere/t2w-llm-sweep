# Iteration 1

## Observations
- All 6 windows were classified SE (logit 2.4-3.0), so the BRB window failed and the 5 healthy ones were false SE alarms.
- SE false alarm: with P = 1 the line f + f_r = 2f - s*f lies 1-3 Hz from the 2nd supply harmonic (2f, -15..-22 dB in every
  window). That is inside the resolution (3.5 Hz), so the SE detector read the harmonic as an eccentricity line (the lower
  line f - f_r = s*f is not measurable, so only the upper line was used).
- BRB: the BRB window has a lower sideband around -4.25 Hz (2sf, s ~ 0.035) at -34 dB and an upper one near -37 dB. The old
  detector had its 10 dB floor gate fail (floor of this noisy 1 s single-phase spectrum is -43 dB; the gate assumed ~100 independent
  search cells, but a 2-pole motor at 1 s has only ~3). The old -45 dB threshold also sits below the healthy
  1 hp noise lines (-39..-42 dB), and "upper may be 12 dB weaker" accepted lone noise lines (healthy case 5: -37 dB lower line, no partner).

## Changes (all in iter1.py)
1. SE: offsets whose upper line f + f_r lies within the resolution of a supply harmonic k f (k >= 2) are discarded. Physical:
   a supply harmonic is not an eccentricity line. For P >= 2 nothing changes (f + f_r <= 1.5 f).
2. BRB floor gate now depends on the number M of independent cells in the search band: 20 log10(sqrt(2 ln M)/1.18) + 2 dB
   (M ~ 100 gives the old 10 dB; M ~ 3 gives ~4 dB).
3. BRB threshold from the one-bar level n/(2R)*0.85 with R = 30 bars (small rotors) minus 2 dB: -39 dB (was -45, set for R = 60).
   Loses sensitivity for large motors with many bars (a one-bar fault of a 60-bar rotor at -43 dB would now be missed); trade-off accepted
   since the old value was below the healthy lines of this motor.
4. BRB sideband partner: the upper line may be at most 3 dB weaker than the lower (was 12), as both come from the same fault.

## Expected result
Logits (Healthy, BRB, VU, SE): case 0 BRB wins (+0.79 vs 0); cases 1-5 Healthy win (BRB -0.1..-1.5, SE < -1.1). Expect 6/6, but the
BRB margin is small (case 0 is ~5 dB above the best healthy window; the healthy case 5 is only ~2.5 dB below the threshold).
Three-phase behaviour is unchanged apart from the BRB threshold/gate and the harmonic exclusion in SE.
