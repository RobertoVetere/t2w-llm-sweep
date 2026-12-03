# REASONING iter1

## What I observed (analysis scripts in `an/`, not used by the network)

* **Why v1 missed case 0.** v1 is a motor network (about 1800 rpm) that works on 0.5 s chunks, which gives 2 Hz bins. Its grid starts at 5 Hz and its tolerance is ±(1 % + 1 Hz). At 500 rpm the shaft runs at 8.33 Hz, FTF is 3.44 Hz, 2xBSF is 45.0 Hz and BPFO is 51.5 Hz. At 2 Hz resolution the cage (FTF) sidebands cannot be separated, and one roller signature spread over many bins never pushes a single-bin z-score above 3. Every logit stayed near 0.03 to 0.14, against a Normal logit of 3. v1 also crashes at 2000 rpm, because 3·BPFI falls above its 600 Hz grid.
* **The roller signature in case 0.**
  * The 2–4 kHz band has kurtosis 50, against 5 to 11 for the healthy windows.
  * In that band the impacts come in bursts spaced about 22 ms apart, which is 2xBSF (45 Hz). The bursts repeat about every 0.3 s, which is 1/FTF.
  * I took the narrow-band component at 2xBSF and computed the spectrum of its amplitude. It peaks at 3.25–3.5 Hz (FTF), 13–14 times the median. So the 2xBSF component is modulated by the cage, which is the textbook roller signature.
  * In the envelope spectrum this energy is smeared over roughly 38–49 Hz and around 85–90 Hz (2xBSF and 4xBSF ± FTF, with slip). It shows up as many bins at 3–5 times the median, not as one sharp line.
* **Case 0 also has a sharp line at 51.4 Hz (6.16x) and 102.6 Hz (12.3x)** in the 4–12 kHz bands, at 10–12 times the median. That is BPFO and 2xBPFO, reduced by about 0.4 % of cage slip. This line is barely modulated (amplitude-modulation depth 0.35, no FTF peak), so it behaves like a stationary race line. Two explanations fit: secondary indentation of the outer race by debris from the roller, or the coincidence 2xBSF + 2·FTF ≈ BPFO in this geometry. Either way, an argmax over "evidence per class" would call case 0 OR.
* **Healthy windows** are very impulsive in the high bands (random track impacts, kurtosis up to 3900). They also carry deterministic lines at 1x, 3x, FTF and 2·FTF of up to about 7 times the median. So kurtosis and raw peak height do not discriminate here.

## What I changed (`iter1.py`, every constant justified in a comment)

1. **The whole 4 s window is analysed in one block**, giving 0.25 Hz resolution, instead of eight 0.5 s chunks. Band-pass filtering and the Hilbert envelope are done exactly in the frequency domain for 9 overlapping bands from 1 to 22 kHz. The best band is kept, as in v1.
2. **The noise floor is local (CFAR).** Each bin is normalised by the median envelope power over [f/1.5, 1.5f]. That neighbourhood has a constant width in orders, so it scales with speed. The result is that noise has unit mean (exponential statistics, with mean = median/ln 2).
3. **Race classes use an energy detector.** The z-score is (mean normalised power − 1)·√(n/1.5) over the bins inside ±(2 % slip + 2 bins) of the race lines:
   * IR: BPFI, 2BPFI and BPFI ± 1x.
   * OR: BPFO, 2BPFO and 3BPFO.
4. **The roller class uses the median of the normalised power** over the cluster 2xBSF·[0.97, 1.01] ± FTF, plus the same around 4xBSF. Its z-score is (median − ln 2)·√n_eff, the analytic distribution of the sample median.
   * Physics: slip and cage transport smear the roller energy, so most bins in the cluster rise.
   * Leaked sharp lines from a race defect raise only a few bins and leave the median unchanged.
   * I also tried mean and trimmed-mean versions. They let race faults and one healthy window trip the roller class, so I rejected them.
5. **Exclusions.** Shaft harmonics (wheel out-of-roundness, unbalance) are removed from every class set. The inner-race family (h·BPFI ± k·1x, |k| ≤ 2) and the outer-race family (h·BPFO) are removed from the roller cluster. The class sets are disjoint.
6. **Root-cause rule.** If the roller median z exceeds TAU, the roller logit is raised to max(race z) + 1. A damaged roller strikes both races and its debris dents them, so race lines can be secondary to it. A race defect alone cannot raise the median of the roller cluster.
7. **Threshold.** The Normal logit is a constant TAU = 6: 5σ for 27 tests (about 1e-5 false alarms), plus 1σ of margin for the colour of the railway envelope that the floor does not remove.

All frequencies come from `t2w_base.fault_orders()` and `rpm`. Nothing is fitted or loaded, and the file contains none of the forbidden strings.

## Results

Logits are [Normal, IR, B, OR].

| case | true | logits | predicted |
|---|---|---|---|
| 0 | B | [6, 0.8, 33.1, 32.1] (roller median z 9.6 > 6, OR z 32) | **B** |
| 1–5 | Normal | maximum fault z 4.8 (IR, case 2); maximum roller z 3.3 | **Normal** (all 5) |

I expect all 6 cases right, balanced accuracy 1.0. The thinnest margin is case 0's roller z of 9.6 against 6. Case 0 is right only because of the root-cause rule; without it, it would be OR.

**Sanity check on synthetic signals** (my own impulse-train simulator; it does not use the cases):
* Geometries 22205, 6205 and a cylindrical roller bearing; speeds 200, 500, 1000 and 2000 rpm; classes N, IR, B and OR; 2 amplitudes, 3 draws each.
* iter1 gets 182 of 252 right; v1 gets 36 (Normal only).
* No healthy window raised an alarm, and no IR or OR fault was relabelled as B.
* The remaining errors are mostly weak faults missed (labelled N). There are also a few weak roller faults read as IR or OR, because their FTF sidebands fall on race lines; in 22205, 2xBSF + 2·FTF ≈ BPFO.

## Open points for the next iteration

* Roller sensitivity is the weakest part, especially for ball bearings at low speed, where the race-family exclusions leave few cluster bins.
* A direct cage-modulation test (amplitude of the 2xBSF narrow-band component at FTF) could make the roller evidence more specific and sensitive. I prototyped it in `an/am.py`, but on these windows it was too noisy to use alone: healthy reached 10.6 against 17–18 for case 0.
