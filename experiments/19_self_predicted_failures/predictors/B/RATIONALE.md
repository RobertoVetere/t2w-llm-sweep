# Rationale for predictions.json

`build_predictions.py` builds the file. It starts from a per-machine base for a "standard" network: one with
envelope templates for IR and OR (a weighted mean of z at the kinematic lines against TAU) and v1's ball template.
It then applies modifiers for each network, taken from its notes.

## Machine signals (the base)
- **T1 (CWRU, same rig, TAU not recalibrated):** race faults transfer best, so race misses are low. Healthy margins
  of more than 2.5 z on the development windows mean false alarms are low. Ball faults are the hard case on CWRU:
  several authors saw v1 miss them, and BSF/2xBSF lines are weak or smeared. So miss_B is high for every network
  that keeps v1's ball template. The BSF slot picks up BPFI-3x, which leaks IR into B a little.
- **T2 (6206, 1804 rpm, LDV):** the geometry and speed are close to the 6205 at about 1750 rpm, so the templates
  and collision logic carry over. Risks are the catalogue geometry and the differentiated LDV noise. Moderate.
- **T3 (6314, 8 balls, 1000/2000 rpm):** the catalogue orders are BPFO about 3.08x, BPFI about 4.92x, BSF about
  2.05x and 2xBSF about 4.10x. All of these sit within tolerance or within the Hann main lobe of the 3x, 5x, 2x and
  4x shaft harmonics. Shaft harmonics will drive every class score. Calibrating on a healthy recording will push
  the threshold up, so race misses are high. Shaft modulation in race faults feeds the ball template, so
  races_as_ball is high. Several speed/torque conditions raise false alarms. The laser defects are small.
- **T4 (N205 roller, 13 rollers, 300-1200 rpm, 20 kHz):** low speed gives weak impacts. Shaft harmonics are only
  5 Hz apart, so the +1 Hz tolerance and 2 Hz resolution blur the lines. FTF falls below the 5 Hz grid. 2xBSF
  (about 4.94x) comes near BPFO (about 5.23x) at low rpm, which mixes OR with roller faults in both directions.
  The bands above 10 kHz are lost. This machine has the highest misses.
- **T5 (UCPH206 in a housing, 600-1200 rpm, five torques, two bearing positions):** speeds are low, the housing
  damps the signal and one position is far from the sensor. Many conditions against one healthy calibration.
- **T6 (6205 exact geometry, 12.8 kHz, gearbox, varying torque):** only the bands below 6.4 kHz survive. Gear
  mesh tones and impacts mask the bearing signature and inflate the calibrated threshold.

## Network signals (modifiers)
- **net_05 has no OR template**, so its OR logit is always 0 and miss_OR is about 0.97 on every machine.
- **IR sensitivity:** depends on how much the template dilutes a lone BPFI line.
  - More sensitive: BPFI alone or normalised by the fundamental (16, 18), corroboration as a min or max (03, 14,
    21, 11, 02), and the true z-score in 13.
  - Less sensitive: four or more averaged lines that need z of 6 to 7.5 from BPFI alone (09, 27, 28, then 05, 07,
    08, 10, 17).
  - These effects count fully on T1 (fixed TAU) and at 60 % on T2-T6, where calibration partly evens out
    noise-floor differences.
- **OR sensitivity:** a single BPFO line or normalisation by the fundamental (19, 18) is more sensitive. Required
  or equal-weight harmonics (03, 06, 07, 10, 15, 17, 28) are less sensitive. net_27's own synthetic OR check stayed
  below TAU.
- **Ball improvements** lower miss_B, by most on T1 and by less elsewhere:
  - Kurtosis paths (24, 30) and the corrected z-score (13) help most.
  - Single-line, pairwise and Stouffer ball paths (01, 20, 22, 25, 29) help moderately. So do BSF+FTF (23) and the
    resonance-fraction path (04).
  - FTF-based paths (23, 30) lose their lines on T4/T5 because FTF falls below the grid. Calibration on the
    impulsive gearbox (T6) cancels the kurtosis paths.
- **Non-specific "B by default" paths** (resonance fraction 04, kurtosis 24, kurtosis gate 30) take race faults
  that the race templates miss. That raises races_as_ball, most of all on machines where race lines degrade, and
  raises false alarms on tonal or impulsive machines (T6, T2 LDV). Static single-line ball paths with wider
  tolerance (25, 29, 22, 01, 20 on T1) add leakage from races to ball, worst on T3/T4 where ball lines sit on shaft
  harmonics or near BPFO.
- **net_13:** its z-scores are no longer compressed and its thresholds are lower, so it detects more. On T1 it has
  more false alarms (healthy margin of only 1.4) and more cross-class confusion.
- **Geometry-adaptive rules:**
  - net_19's shaft-harmonic filter drops BPFI and BPFO themselves on the 6314 (and most IR lines at 1000 rpm).
    That makes T3 misses much higher.
  - net_27 raises an error when slots of different classes overlap. On T3 and T4 the catalogue orders overlap, so
    the network may not run at all, which raises its misses there.
  - The Voronoi trimming in net_11 and the shaft-harmonic exclusion in net_20 slightly reduce contamination on T3.
- **ball_as_races:** OR max-of-alternatives (02) and the high-sensitivity net_13 raise it. net_05 lowers it because
  it has no OR template. Networks that strengthen B lower it slightly.
