# STOP (iteration 2)

iter1 already classifies all 6 cases correctly (re-run: Healthy x5, BRB x1; accuracy 1.00).

No further change has a physical explanation that these cases can support:
- The only remaining weakness is thin margins: case 0 (BRB) is +0.33 logit (~2 dB over its gates) and case 5 (Healthy)
  is -0.2 logit (~1.2 dB under). One BRB window and five healthy windows cannot tell us whether the 8 dB floor gate or
  the -45 dB absolute threshold should move. Any shift would be tuning on these cases, which is not allowed.
- Both thresholds already carry written physical arguments (one bar in 60 -> -36..-43 dB; healthy cages <= -50 dB;
  extreme-value bound of 8 dB for a one-sided search).
- The two lowest-risk "improvements" (restoring the upper-sideband requirement, or adding a slip-consistency check on
  the 1-2s line against rated_slip) would either break the alternator case (no upper line, observed -51 dB) or add
  untestable parameters. The observed line (52.75 Hz, 2sf = 7.25 Hz, s = 0.060) is within the allowed slip span
  (1.5 x 0.042 = 0.063), so it already passes the physical range check.
- Changes to SE/VU affect classes with no examples here and would break preservation by reasoning.

Recommendation: keep iter1.py; collect more BRB windows from this motor before adjusting the BRB gate.
