# STOP — iteration 2 (draw 4)

iter1 stays the final network. Its balanced accuracy on the 20 cases is 0.90: 18 of 20 correct, with only windows 13 and 14 (true B) predicted as OR. I found no further change that has a physical explanation and would fix these two windows. The only change I could explain physically leaves the accuracy the same and makes the error type worse, so I did not make it.

## What I checked (scripts in `analysis/`)

1. **Is there any ball signature in windows 13 and 14?** (`slots.py`, `ftf_comb.py`, `env_peaks.py`)
   I looked at the best-band envelope z-scores at every ball-related line: BSF, 2·BSF, 4·BSF, FTF, 2·FTF, 3·FTF, 2·BSF ± FTF, and the FTF harmonics up to 20·FTF.
   - Window 13 (7 mil): no ball line goes above z ≈ 2.2. The two largest envelope peaks are 3.57x and 3.63x, the two grid bins on each side of BPFO (3.585x). This is the same pattern as the true OR windows 15–19. So the signal itself looks like a weak outer-race signature.
   - Window 14 (21 mil): every probed line is at z ≈ 1–2.8 and none stands out. The top peaks (0.55x, 3.33x, 3.40x, 1.04x, 4.37x, 10.8x) match no defect frequency of this geometry.
   A physics-based detector can only report a ball fault if at least one ball-kinematic line is present, and these two windows have none.

2. **Is the impact content non-Gaussian, i.e. is something repeatedly striking?** (band kurtosis, inline check)
   Windows 13 and 14 have kurtosis ≈ 0 in every band, the same as the Normal windows. Windows 10–12 have 5–12. So the "impulsiveness" detector proposed at the end of iter1 cannot help with these two windows.
   Their RMS is 2–3 times the Normal RMS. But an absolute vibration level depends on the sensor, the mounting and the machine. It cannot be carried to another machine with only the geometry and speed changed, so I rejected it.

3. **Requiring OR evidence to stand above the cage comb** (`comb_score.py`)
   For any bearing, BPFO = N_b · FTF (exactly 9·FTF here). So a cage-modulated ball fault, whose envelope is a comb at multiples of FTF, also puts energy on BPFO. A natural rule is: OR evidence = z(BPFO lines) − mean z of the FTF-comb lines that do not coincide with shaft harmonics or IR lines.
   - Result: the OR scores for windows 13 and 14 drop to about 1.1–1.2, below the OR threshold of 2.12. But they become **Normal**, not B, because their B score is still below threshold (−0.22 and −0.27).
   - The comb level is not specific to ball faults. It is about 0.9 in the IR windows, about 1.1 in OR window 15, and about 1.1 in windows 13 and 14. Only windows 10–12 (≥ 1.6) clearly stand out. So the comb cannot be turned into positive ball evidence without picking a threshold between these 20 values, which would be fitting the cases.
   - Turning "fault in the wrong class" into "no fault" makes things worse for maintenance: a missed alarm costs more than a mislabelled one. The accuracy does not change either. **Rejected.**

4. **Requiring each OR harmonic to be individually significant** (soft-min of BPFO and 2·BPFO at z = 3)
   The physical argument is that a periodic impact train gives harmonics of similar size. But true-OR window 18 would pass by only 0.1, and weak OR faults on other machines would be lost. This is a threshold placed between the cases, not physics. **Rejected.**

## Conclusion
The two remaining errors come from the signals, not from a missing piece of physics. Window 13 really does carry a weak BPFO line and no ball line. Window 14 has no line structure at all. Any rule that turns them into B would be fitted to these two windows and would not transfer to other machines. iter1 already has the most physical tools available to this architecture: ball template from the ball-defect mechanism, automatic removal of lines that collide with shaft harmonics or other classes, and per-class 3-sigma thresholds derived from v1's Z = 3. I recommend keeping iter1 (0.90, no false alarms, all IR and OR correct).

To make progress, the network would need information it does not have now: longer windows (finer resolution than the current 2 Hz, to resolve the FTF ≈ 11.5 Hz comb cleanly) or a second sensor (fan-end accelerometer).
