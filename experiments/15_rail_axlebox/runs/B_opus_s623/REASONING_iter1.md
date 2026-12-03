# REASONING — iteration 1

## What I observed

The window is 500 rpm, so fr = 8.33 Hz. From `fault_orders()`: FTF 3.44 Hz, BSF 22.5 Hz, 2BSF 45.0 Hz, 4BSF 90.0 Hz, BPFO 51.5 Hz and BPFI 73.5 Hz.

* **Case 0 (roller fault).** The strongest envelope line is at **3.50 Hz, which is FTF, the cage frequency**. Its harmonics also show (6.75 Hz and 10.25 Hz). There is a line at 2BSF (45 Hz) and a cluster around 4BSF (87.5 to 94 Hz), which is 4BSF with ±FTF sidebands. This is the textbook roller-defect signature. The defect hits both races once per spin, which gives the 2BSF and 4BSF lines. The cage carries the defect in and out of the load zone, so the impact train is amplitude-modulated at FTF.
* I made my own band-by-band envelope spectra over the full 4 s (scripts in `an/`). In every band above 2 kHz, **the FTF line in case 0 is 4 to 11 times the median. In the 5 healthy windows it is at most about 2 times the median.** Below 2 kHz the healthy windows also have FTF-like lines (up to 8 times the median), which is wheel/rail and suspension modulation. 2FTF sometimes reaches about 3 times the median in healthy windows. 2BSF alone is weak in case 0 (about 2.5 times) and also appears at that level in healthy windows (cases 1 and 5).
* The healthy windows are themselves very impulsive (kurtosis up to 68, from rail joints), so kurtosis or energy cannot be used.
* **Why v1 missed the fault:**
  1. 0.5 s chunks give 2 Hz resolution, and FGRID starts at 5 Hz, so FTF is invisible.
  2. The B template is a *mean* of 2BSF, 4BSF and BSF, so one strong harmonic is diluted.
  3. The z-score is inflated by deterministic lines.
  4. Separately, v1 crashes above about 1700 rpm with this geometry, because 3·BPFI falls outside its 600 Hz grid.

## What I changed (`iter1.py`)

1. **One envelope spectrum per 4 s window.** It is a Welch average whose segment length comes from physics: 4 bins per FTF spacing, so that a carrier and its cage sidebands are resolved with Hann's ±2-bin main lobe. This gives the full 4 s at 200 rpm, about 1.2 s × 5 averages at 500 rpm, and about 0.3 s × 25 at 2000 rpm. The envelope rate is 3 kHz, so 3·BPFI stays inside the spectrum up to 2000 rpm.
2. **Demodulation bands from 2 to 22 kHz.** Below 2 kHz the axlebox envelope is dominated by non-bearing modulation.
3. **Background.** The spectrum is divided by the known noise shape (√(1−f/W) for a band of width W, times the sinc response of the pooling). Then it is divided by the global median over 0.2x to 30x shaft. I also tried a local running median: it was rejected because the dense ±FTF sideband clusters of a roller fault raise it and hide the fault (case 0 fell from 5.4 to 3.1).
4. **B = min(carrier, modulation)**, a soft AND that encodes the physics of a roller defect:
   * carrier = the strongest of {2BSF, 4BSF, BSF, 2BSF±FTF, 4BSF±FTF};
   * modulation = FTF and 2FTF weighted by the Fourier amplitudes of the Stribeck load zone (ε = 0.5, n = 10/9, which gives weights 1 : 0.45, computed in `load_zone_harmonics()`). An isolated 2FTF, as seen in healthy windows, therefore cannot fire B.
5. **IR / OR** keep the v1 templates: the same harmonics and the same weights (1, 1, 0.5, 0.5 and 1, 1).
6. **Common slip hypothesis.** All lines of a family are read at f0·(1+s) ± 1 bin, for s on a grid (±1 % for race lines, ±2 % for rolling-element and cage lines). The grid step is 2 bins at the highest line, so the read-outs tile the axis without gaps.
7. **Thresholds from statistics, not from the cases.** For each class, the threshold is the amplitude/median ratio that noise exceeds with probability ALPHA/looks. The noise model is Gamma(n_eff), the Welch average with Hann 50 % overlap correction. "Looks" means the bins × slips × bands that the class scans, and ALPHA = 0.1 % per class. Logit = TAU · score / threshold, and Normal = TAU = 3. At 500 rpm the thresholds are IR 2.14, B 2.17, OR 2.04.
8. **Ambiguity guard.** Lines that coincide (within tolerance) with another class's lines are dropped. For the modulation term, a line that coincides with 1x shaft is also dropped.

All frequencies come from `t2w_base.fault_orders()`. Nothing is copied from the cases. The only choices made by inspection, each with the physical reason given in a code comment, are the band floor of 2 kHz, the slip ranges (1 % and 2 %) and ALPHA.

## Expected result on these cases (verified by running the network)

| case | true | logits [N, IR, B, OR] | predicted |
|---|---|---|---|
| 0 | B | 3.00, 1.86, **4.27**, 2.37 | B |
| 1 | N | **3.00**, 1.78, 1.54, 2.22 | N |
| 2 | N | **3.00**, 1.83, 2.11, 2.19 | N |
| 3 | N | **3.00**, 1.99, 1.83, 2.63 | N |
| 4 | N | **3.00**, 1.92, 1.82, 2.12 | N |
| 5 | N | **3.00**, 1.68, 1.69, 2.01 | N |

I expect 6/6 correct, a balanced accuracy of 1.0. The tightest margin is case 3 OR (2.63 against 3).

## Checks of IR/OR preservation and generalisation (synthetic only, not used to set anything)

* I simulated impact trains, each exciting a random resonance between 3 and 15 kHz, in white noise. IR is modulated at 1x, OR is unmodulated, and B is at 2BSF with load-zone modulation at FTF. I tested at 200, 500, 1000 and 2000 rpm, with both this axlebox geometry and the SKF 6205 geometry.
  * At SNR 0.1, iter1 classified every N, IR, B and OR case correctly in all 8 configurations. v1 missed B at 200 rpm and crashed at 2000 rpm with the axlebox geometry.
  * At SNR 0.05, iter1 is still correct everywhere except B at 200 rpm on the 6205 geometry (3 missed) and 2000 rpm on the 6205 geometry (1 missed). v1 lost most IR and B cases and crashed at 2000 rpm with the axlebox geometry.
* Pure white noise: about 0 to 1.5 % of windows are flagged at 300 to 1800 rpm. That is a bit above the 0.3 % budget, because the Bonferroni count is approximate.

## Known limitations

* B needs the FTF load-zone modulation. A roller defect under purely axial or uniform load would not modulate at FTF and would be missed. That is acceptable for a radially loaded axlebox, but it matters if the network is moved to such a bearing.
* With this geometry, 2BSF+2FTF (6.23x) lies 0.7 % from BPFO (6.19x). A strong roller fault therefore also raises the OR score (case 0: OR 2.37, under threshold). A stronger fault could push OR above threshold, although B should still win.
* At 200 rpm only one 4 s periodogram is available (n_eff = 1), so the thresholds rise to about 4 and sensitivity is lower.
