# REASONING — iter1

## What I observed (analysis scripts in `analysis/`)
- **Normal**: z at every fault line is at most about 0.7. The envelope spectrum still has strong lines that are not faults: 4x shaft (z of about 4–5, up to 12 in the 3–6 kHz band), plus 1x and 2x. Any detector must keep away from shaft harmonics.
- **IR**: BPFI is clearly present in all 5 windows (z 4–9). v1 missed 3 of them only because the v1 score (a weighted mean over 4 lines, about 1.8–2.2) was compared with TAU = 3. TAU = 3 is a single-line 3-sigma level, and it is too strict for an *average* of several lines. The IR windows also light up the v1 "BSF" slot (z 4–5), because BPFI − 3x ≈ 2.40x falls in the BSF window (2.357x). So in this geometry the BSF fundamental is not specific to ball faults.
- **B**: the v1 B template (BSF, 2BSF, 4BSF) misses the main ball signature. Windows 10, 11 and 12 show **FTF and its harmonics** (z 3–7 at FTF, 2FTF and 3FTF) and 2BSF and 2BSF − FTF (z 2–4). This matches the ball-defect mechanism: the spall hits both races once per spin turn (2·BSF), and the cage carries the ball through the load zone once per cage turn, which modulates the impacts at FTF. Window 13 (7 mil) has its biggest line at BPFO (z 3.3) and no ball pattern. Window 14 (21 mil) is spread out: every line sits at z of about 2–2.7 and nothing stands out.
- **OR**: BPFO and 2·BPFO are very strong (z 6–12). No change is needed.

## What I changed
1. **B template**: now 2·BSF (weight 1), FTF (1), 2·FTF (0.5), 3·FTF (0.5), 2·BSF ± FTF (0.5). The BSF fundamental and 4·BSF are removed. All orders come from `fault_orders()`.
2. **Automatic de-confliction**: a line is dropped if its tolerance window overlaps a shaft harmonic 1x–6x (healthy machines have unbalance, misalignment and coupling lines there, like the 4x line in Normal) or overlaps a main (weight-1) line of another class. For the 6205 at 1730–1797 rpm this drops only 2·BSF + FTF = 5.11x, which is too close to 5x. The rule is computed from the geometry and speed, so it still applies after the network is moved to another machine.
3. **Per-class significance threshold** instead of the constant TAU = 3. The class score is a weighted mean of unit-variance z-values (LayerNorm). Under "no fault", its standard deviation is 1/√n_eff, with n_eff = (Σw)²/Σw². Applying v1's 3-sigma test to the mean gives a threshold of 3/√n_eff: IR 1.58, B 1.42, OR 2.12. Logits are Normal = 0 and fault = score − threshold, so the most significant fault wins. No threshold was tuned on the cases. It comes from the same Z = 3 as v1.

## Result on the 20 cases (verified by running `analysis/eval_iter1.py`)
Balanced accuracy is **0.90** (v1: 0.60).

| true \ pred | N | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 0 | 5 | 0 | 0 |
| B | 0 | 0 | 3 | 2 |
| OR | 0 | 0 | 0 | 5 |

- Correct: 0–12 and 15–19. Normal keeps a margin of 1.2 or more, so there are still no false alarms. The smallest IR margin is window 6 (+0.25).
- Wrong: **13 and 14 (B → OR)**. Both scores are near 0 (OR +0.08 and +0.21, B −0.22 and −0.27), so these are weak detections. Window 13 has no ball pattern at all and its strongest line really is at BPFO. I did not add rules to force these two cases. A change aimed only at them would be fitting the data, not physics.

## Ideas for the next iteration
- Use the spectral kurtosis or crest factor of each band as a "something is impacting" detector, to separate weak faults from Normal without needing a matching line.
- Use a longer window, or add a cepstrum/autocorrelation step. With 0.5 s windows the resolution is 2 Hz, which is coarse next to FTF ≈ 11.5 Hz.
