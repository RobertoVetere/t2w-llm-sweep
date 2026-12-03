# REASONING iter1

## What I observed

1. **The IR signature in case 0 is strong and textbook.** On the full 4 s envelope spectrum (analysis scripts in `an/`),
   every resonance band 1-22 kHz shows BPFI (8.85x, 0.4 % above the kinematic 8.815x: normal slip) at 20-40x the
   median floor. Its sidebands at ±1x, ±2x and ±3x are also there, along with 2xBPFI and strong 1x-5x shaft lines.
   That is the load-zone amplitude modulation of a defect that turns with the shaft. In the healthy windows no
   template line goes above about 3.5x the floor. Lines at BPFO, BSF and 2xBSF stay at 1-2x in case 0.
2. **v1 never fires on this sensor, because of a units bug.** v1 normalises the envelope spectrum with
   `LayerNorm(eps=1e-5)`. On this accelerometer the spectrum values are about 1e-4, so their variance (about 1e-8)
   is much smaller than eps. All "z-scores" come out below 1 (the largest is 0.7 at the 8 Hz shaft line), so the
   IR score is 0.2-1.0 and can never pass `TAU = 3`. v1 was written for a sensor with about 1000x more amplitude.
   This is the main cause of the miss.
3. **v1 is also badly matched to low axle speeds.**
   - It uses 0.5 s chunks, which give 2 Hz resolution (Hann main lobe ±4 Hz). At 500 rpm, BPFI and its ±1x sidebands
     are only 8 Hz apart.
   - The grid starts at 5 Hz, so 1x and FTF are lost below about 300 rpm.
   - The grid stops at 600 Hz. `HandNet(2000)` crashes, because 3xBPFI is beyond the grid.
   - 3xBPFI carries a weight of 1/3 of the IR score. Here it sits in the floor.
4. **Geometric coincidences in this bearing.** Because BPFI + BPFO = NB:
   - 3xBPFO (18.56x) falls on 2xBPFI+1x (18.63x).
   - 4xBSF (10.80x) falls on BPFI+2x.
   - 2xBSF+FTF (5.81x) falls on BPFI−3x.

   In my first draft these lines leaked IR evidence into B and OR.

## What I changed (iter1.py)

- **Whole 4 s window, one envelope spectrum.** This gives 0.25 Hz resolution and a coherent gain of about √8 for
  periodic lines. I removed the 8-chunk averaging. The filter bank is the same as v1 (5 bands, 255 taps from
  `t2w_base.bandpass`). Rectification is |y|, then AvgPool 16, which gives an envelope at 3 kHz with a 1.5 kHz
  Nyquist. That is enough for 2xBPFI+1x at 2000 rpm for any common bearing.
- **Scale-free normalisation.** Each line's SNR is its amplitude divided by the median of the envelope spectrum.
  The median is taken between 0.5 orders and (highest template order + 1.5) orders. The envelope floor of
  band-passed noise is flat there, and the median ignores the few bins that hold real lines. Sensor gain cancels
  out: case 0 gives identical logits at ×1e-3, ×1 and ×1e3.
- **Frequency axis in orders.** All lines come from `fault_orders()` times rpm/60. Tolerance windows are 1.5 % for
  race lines (cage slip plus speed error) and 3 % for rolling-element lines (spin slip), plus one bin each.
- **Templates with physical modulation.**

  | Class | Lines (weight) | Physical reason |
  |---|---|---|
  | IR | BPFI (1), BPFI±1x (0.5 each), 2xBPFI (0.5) | Load-zone modulation at shaft speed |
  | B | 2xBSF (1), BSF (0.5), 2xBSF±FTF (0.25 each), 4xBSF (0.5) | Cage carries the roller through the load zone |
  | OR | BPFO (1), 2xBPFO (0.75), 3xBPFO (0.5) | Fixed race in the load zone, so no modulation |

- **Coincidence exclusion (geometry-driven, computed at construction).** A secondary line gets weight 0 if it falls
  within the summed tolerances (+2 bins) of a line of another condition. The other conditions are:
  - IR: k·BPFI ± m·1x, for k = 1, 2 and m ≤ 3
  - OR: k·BPFO, for k ≤ 4
  - B: BSF, 2BSF, 4BSF, 2BSF±FTF
  - shaft: 1x-5x

  For this bearing this drops 2xBSF±FTF, 4xBSF and 3xBPFO. Primary lines are always kept.
- **Noise-referenced evidence.** Each line's evidence is `relu(ln SNR − ln k50(n))`. Here k50(n) is the median of
  the maximum of n Rayleigh bins (a closed formula), and n is the size of that line's search window. This makes the
  threshold mean the same at 200 rpm (narrow windows) and at 2000 rpm (wide windows).
- **Head.** Class evidence is the weighted mean over its lines, then the max over bands. The logits are: Normal = 0,
  and fault = evidence − ln 2. In words, the family must stand on average 2x above the noise maximum, which is about
  4x the floor. On Gaussian noise one bin exceeds 4x the median with probability about 1.5e-5.

## Checks (not used to set any parameter)

- **Cases.** Logits at 500 rpm:
  - case 0: IR = +1.97, B = −0.66, OR = −0.58, so IR is predicted.
  - cases 1-5: every fault logit is between −0.34 and −0.64, so Normal is predicted.
  - The result is unchanged for rpm = 495 and 505 (±1 % speed error).
- **Pure Gaussian noise** at 200, 500, 1000 and 2000 rpm (40 windows each): the maximum class evidence was 0.48,
  against a threshold of 0.69, so there were no false alarms.
- **Synthetic impulse-train faults** (`an/sim.py`: resonance at 3-9 kHz, IR modulated at 1x, B modulated at FTF)
  for FAG 22205 and SKF 6205 at 200-2000 rpm:
  - There was no confusion between fault classes.
  - Detection threshold: about amplitude 2 at 200-500 rpm and about amplitude 1 at 1000-2000 rpm.
  - Under the same conditions v1 detects later or not at all: it needs amplitude 4 for IR and B, it misses
    everything at 200 rpm, and it crashes at 2000 rpm. So B and OR behaviour is preserved or improved.

## Expected result on these cases

All 6 should be correct: case 0 as IR, cases 1-5 as Normal. That gives a balanced accuracy of 1.0.

## Known limitations / next steps

- **Exact coincidence of two primary lines.** If a geometry has 2xBSF ≈ BPFO (possible for some cylindrical
  bearings), B and OR cannot be told apart from the primary lines. The tie-break would have to use the FTF
  sidebands or BSF itself. The current rule keeps both primaries, so a B fault there can be called OR. It does not
  happen for the FAG 22205 or the SKF 6205.
- **Margin on healthy windows.** The healthy margin is about 0.35-0.6 logits. Impulsive track events (rail joints:
  case 2 has kurtosis 35) could raise the floor locally. A spectral-kurtosis band choice could help if false alarms
  appear.
- **Speed variation.** The 4 s window assumes a nearly constant speed. Strong acceleration would smear lines;
  order tracking would be the fix if the depot provides a speed signal.
