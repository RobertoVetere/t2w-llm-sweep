# REASONING — iteration 1

## What I observed
- All six windows are at 500 rpm, so the shaft frequency is fr = 8.33 Hz and BPFI = 8.815 x fr = 73.5 Hz.
- I computed the envelope spectrum of the whole 4 s window (Hilbert envelope, 0.25 Hz resolution) in five bands. In case 0
  (IR) the BPFI line is 23-37 times the spectrum median in every band, BPFI +-1x is 17-30 times, 2xBPFI is 7-13 times, and
  1x is 30-45 times. In the healthy cases every one of these lines is at most about 4 times the median. Outer-race and
  rolling-element lines stay at noise level (about 1-3 times the median) in all six cases. The fault is easy to see, so
  v1 missed it because of how it measures the spectrum, not because the signal is weak.
- Why v1 missed it:
  1. **Resolution.** v1 works on 0.5 s chunks, so its bins are 2 Hz wide and the Hann main lobe is +-4 Hz. At
     500 rpm the +-1x sidebands are only 8.3 Hz away, so the lines and sidebands blur together. Each chunk also holds
     only about 37 impacts. v1 was written for a motor at 1800 rpm, where these problems are much smaller.
  2. **Normalisation.** v1 takes a z-score over 5-600 Hz. An IR fault fills the spectrum with a comb of lines (k x BPFI,
     +-m x fr, and 1x, 2x, 3x), which inflates the standard deviation and pushes every line's z-score down. The IR score
     only reached 0.77, below TAU = 3.
  3. **Template.** v1 uses 3xBPFI, which is weak here. 2xBPFI is the clearer second harmonic.
- Two healthy windows have high kurtosis (38 and 60), probably from isolated shocks such as rail joints. Any test based
  on impulsiveness alone would raise false alarms, so the decision has to rest on periodicity at bearing frequencies.

## What I changed (`iter1.py`)
1. **One envelope spectrum over the whole 4 s window, computed with an FFT, instead of averaging eight 0.5 s chunks.**
   This gives 0.25 Hz resolution and 8 times more impacts per estimate. The chain is: FIR band-pass bank (same
   windowed-sinc design as v1, 6 bands from 1 to 22 kHz including a wide 2-15 kHz band) -> |.| -> AvgPool 16 (envelope
   at 3 kHz, which leaves room for 3xBPFI at 2000 rpm) -> remove the mean -> Hann window -> |rFFT|.
2. **Robust noise floor.** The spectrum is divided by its median between 0.2 fr and just above the highest template
   line. The median is not inflated by a fault comb, and for noise-only bins it is the Rayleigh median.
3. **Score for each line = log(peak / x_m).** The peak is the maximum inside a window of +-(1.5 % slip + 1.5 bins).
   x_m is the expected noise maximum of that window, from Rayleigh statistics: 2^(-x_m^2) = ln2 / m_eff, with
   m_eff = bins / 2 because Hann bins are correlated in pairs. A noise-only line therefore scores about 0 whatever the
   speed, slip or geometry, so the threshold carries over to 200-2000 rpm.
4. **Templates written from the defect kinematics.** All orders come from `fault_orders()`.
   - IR: BPFI (weight 1), 2xBPFI (0.5), BPFI +-1x (0.5 each). The +-1x sidebands are there because the defect rotates
     with the shaft through the load zone.
   - B: 2xBSF (1), BSF (0.5), 4xBSF (0.5), 2xBSF +-FTF (0.5 each). The FTF sidebands are cage modulation.
   - OR: BPFO (1), 2xBPFO (0.7), 3xBPFO (0.5), with no modulation because the defect is stationary.
   The family score is the weighted mean of the line scores, and the final family score is the maximum over bands.
5. **Removing ambiguous lines, decided from geometry alone.**
   - A secondary line is dropped if its window would reach the main lobe of an integer shaft harmonic, or if it overlaps
     the extended comb of another family (IR: k x BPFI +- m x fr; B: k x BSF +- FTF; OR: k x BPFO). Wheel, axle and
     unbalance problems produce k x fr combs, and the shaft comb in case 0 is strong.
   - Secondary-line windows also stop 2 bins short of any k x fr line.
   - The fundamental is always kept with its full slip window, but it counts half when it is ambiguous.
   - For this bearing this removes coincidences that v1 ignored: 4xBSF = BPFI+2, 2xBSF+FTF = BPFI-3, 2xBSF-FTF = 5x
     shaft, and 3xBPFO is close to 2xBPFI+1. Before this rule, case 0 pushed the B score up to the Normal threshold.
6. **Head:** Normal logit = log(T_FAULT) with T_FAULT = 2.5; fault logits = family scores. The threshold comes from
   noise statistics: a line 2.5 x_m above the floor (about 4 x the median for typical windows) occurs by chance in a
   noise-only window with probability about m x 2^-16, roughly 1e-4.

## Expected result on these cases (checked by running the network)
| case | true | logits (N, IR, B, OR) | predicted |
|---|---|---|---|
| 0 | IR | 0.92, 2.64, 0.20, 0.19 | IR |
| 1-5 | Normal | 0.92, at most 0.58 for any fault | Normal |

I expect all 6 to be correct (balanced accuracy 1.0). Case 0 clears the threshold by about 1.7 in log units, and the
healthy cases stay at least 0.34 below it.

## Checks on the classes and conditions not in the data
I made synthetic signals for three geometries (spherical FAG 22205, SKF 6205 ball, a 14-roller cylindrical bearing) at
200, 500, 1000 and 2000 rpm. Each signal is impacts at the fault rate exciting a 4.2 kHz resonance, with IR modulated by
fr and B modulated by FTF, plus noise and 1x and 3x shaft tones. I also replayed the 5 real healthy windows as if they
had been recorded at those speeds.
- No false alarms anywhere: the largest fault logit on the healthy windows was 0.72, against a threshold of 0.92.
- IR and OR were detected at every speed and geometry at the stronger amplitude.
- B was detected for the spherical and ball bearings.
- **Known weak spot:** for the cylindrical geometry the synthetic B fault was sometimes called OR. Its 2xBSF-FTF cage
  sideband falls inside the BPFO window, so the OR fundamental gets support from the B fault.
- Weak faults at 200 rpm (fewer than 30 impacts per second) fall below the threshold. That is the conservative side.

## Open points for next iterations
- B/OR disambiguation when cage sidebands of 2xBSF land near BPFO. One option is to penalise the OR family when the
  energy in its window is accompanied by FTF sidebands, since a real OR defect has no modulation.
- The rpm used is nominal. Case 0's BPFI peak sits about 0.4 % above the nominal value, which is within the 1.5 % slip
  tolerance.
