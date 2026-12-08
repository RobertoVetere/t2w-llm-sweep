# REASONING — iteration 1

## What I observed
- v1 gets the 5 healthy windows right with a large margin: every fault score is at most 0.54, while the alarm level is TAU = 3.
- I ran the v1 front end on these windows (`ana1.py`). The healthy envelope spectra are dominated by shaft harmonics (2x, 4x and 6x, z up to 4.8 in the 3-6 kHz band). Every ball-related slot (BSF, 2xBSF, 4xBSF, 2xBSF±FTF, BSF±FTF) stays at z ≤ 0.7, even with a 2 % tolerance.
- So there is a lot of unused margin on the ball side. v1's B score is a fixed weighted mean: (0.5·z(BSF) + z(2xBSF) + z(4xBSF)) / 2.5. A ball defect that shows only one line (for example 2xBSF at z = 6) gets a score of 2.4 < 3 and is reported as Normal. Ball faults are known for incomplete, intermittent envelope spectra. The defect rolls in and out of the load zone and changes orientation as the ball spins, so all three lines rarely appear together. This is the most likely way the field ball fault was missed.

## What I changed (only the B score; IR and OR are exactly v1's)
`score_B = max(v1 B score, best of these new patterns)`, with every pattern built from the same z-scored envelope spectrum:
1. **Any two of {BSF, 2xBSF, 4xBSF}, averaged.** Two harmonics of the ball family are enough evidence, and you no longer need all three.
2. **2xBSF averaged with one cage sideband (2xBSF ± FTF).** The cage carries the ball, so the ball impacts are amplitude modulated at FTF. This is the pattern specific to a ball defect.
3. **A single ball line (2xBSF or BSF) with weight 1/2**, so it must reach z ≥ 2·TAU = 6 on its own. In healthy windows the largest z anywhere is < 5, and it sits at shaft harmonics outside the ball slots.
- Tolerance for the ball lines is 1.5 % + 1 Hz (v1 uses 1 %). Rolling elements skid more than the races do, typically by 1–2 %. The limit stays under 2 % so that the 2xBSF window (4.713x) does not reach the IR modulation line 2xBPFI − 6x (4.830x). The sidebands keep the 1 % tolerance so that 2xBSF − FTF (4.315x) stays clear of BPFI − 1x (4.415x).
- 3xBSF is excluded on purpose. At 7.07x it is 1.4 % from 2xBPFO (7.17x), an outer-race line.
- All frequencies come from `t2w_base.fault_orders()`. The thresholds are TAU (v1) and 2·TAU, and the weights are means (1/2). Nothing is fitted.

## Checks
- On the 5 healthy cases, iter1 gives logits N = 3.00, with B scores between 0.20 and 0.41. All 5 are Normal.
- Synthetic check (`ana2.py`, not used to set any weight): I added resonance bursts at the fault rate to the healthy windows.
  - Ball bursts with FTF modulation: iter1 detects them at half the amplitude v1 needs (4 vs 8 × signal std).
  - Ball bursts without modulation: iter1 detects them earlier than v1 as well.
  - Synthetic IR and OR: predictions are identical to v1 at every amplitude. No IR or OR case is taken over by B.

## Expected result on these cases
5/5 Normal, so balanced accuracy on the classes present is 1.00 and there are no false alarms. I can't verify the missed ball fault itself, because its recording was not kept. The change targets the mechanism that most plausibly hid it: v1 diluted an incomplete ball signature by averaging it.
