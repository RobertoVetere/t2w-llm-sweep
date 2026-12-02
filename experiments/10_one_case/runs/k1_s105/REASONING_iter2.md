# REASONING iter2

## What I observed
iter1 was accepted (6/6), but the ball-fault decision was thin: B = 3.49 against TAU = 3.
Envelope z-spectra of window 0 (ball, 21 mils, 1730 rpm, fr = 28.8 Hz), best band 3-6 kHz. I got them
with my own scripts `ana2.py`/`ana3.py`, which use the same front end as the network:
- cage line at 11-12 Hz (kinematic FTF 11.5 Hz): z 4.7
- ball spin at 64-65 Hz (kinematic BSF 68.0 Hz, -4.4 %): z 4.7
- 2xBSF observed at 129-130 Hz (kinematic 135.9 Hz, the same -4.4 %), plus 140-141 Hz (= 2xBSF + FTF), z 3.3-3.4

The 2xBSF line is lost for two reasons. iter1's guard removes every bin within 4 Hz of BPFO+1x
(132.2 Hz), and that is correct, because that region cannot be told apart from an outer-race
sideband. The slot keeps only 136-137 Hz, where z is 1.07. iter1 averaged BSF and 2xBSF as if they
were two separate pieces of evidence, so this masked slot pulled the B score down by about 1.2.

Healthy windows (1-5) have one main line, 4x shaft (~116 Hz, z 4-5), and its 2nd harmonic. Every
B-related bin is below 0.6.

## What I changed, and why (B path only)
1. **One ball-spin slot covering BSF and 2xBSF (max over the union of their bins).** A ball defect
   strikes one race per spin (BSF) when the defect is asymmetric, or both races (2xBSF). Which line
   shows depends on the defect. The two are alternative signs of the same spin mechanism, not two
   separate pieces of evidence, so the right way to combine them is a max, not a mean. A spin
   harmonic that the IR/OR guard masks for a given geometry and speed now just adds fewer bins. It
   no longer drags the score down.
2. **B score = mean of two independent mechanisms with equal weight:** cage modulation (FTF) and
   ball spin.
3. **Downward tolerance of ball and cage lines = SLIP + SYM_TOL = 4 %** (iter1 used 3 %). The error
   in the speed reading (±1 %, which applies to every line) and slip (0-3 %, which only slows balls
   and cage) are independent, so the worst-case offsets add. iter1 used the larger of the two
   instead of their sum.
4. Kept as before: the IR/OR/shaft guard, 4xBSF excluded, FTF sidebands excluded (they are weaker
   than their carrier and would only add noise bins), TAU = 3, and the filters, envelope, Fourier
   stage and z-score. The IR and OR templates and weights are identical to v1, so the IR and OR
   logits are unchanged bit for bit (checked on the cases).

All frequencies come from `fault_orders()`, and the guard radius comes from the window length.
Nothing was fitted.

## Check on IR/OR behaviour (there are no real IR or OR windows)
I wrote a synthetic sanity test (`ana4.py`): 40 trials per class, with decaying resonance bursts at
2-9 kHz, IR bursts amplitude-modulated at 1x, OR bursts at BPFO, B bursts at BSF or 2xBSF (0-5 %
slip) gated by FTF, plus 1x shaft and noise. Correct counts for v1 / iter1 / iter2:

| class | v1 | iter1 | iter2 |
|---|---|---|---|
| IR | 40 | 40 | 40 |
| OR | 40 | 40 | 40 |
| Normal | 40 | 40 | 40 |
| B | 5 | 3 | 24 |

These signals come from my own toy model, so they only show that nothing gets worse. They are not
evidence of real-world accuracy.

## Expected result on these cases
| # | true | iter1 logits N/IR/B/OR | iter2 logits N/IR/B/OR | iter2 |
|---|---|---|---|---|
| 0 | B | 3.00 / 0.79 / 3.49 / 1.70 | 3.00 / 0.79 / **4.69** / 1.70 | B |
| 1-5 | Normal | B <= 0.24 | B <= 0.34 | Normal |

I expect all 6 correct (balanced accuracy 1.0). The B margin over TAU grows from 0.49 to 1.69. On
healthy windows the B logit rises slightly (by at most 0.16, because the slot has more bins to take
a max over) and stays far below 3.

## Remaining risks / ideas
- The 4.4 % offset of the observed spin lines is close to the 4 % tolerance (bin 65 Hz sits at the
  edge of the 1 Hz grid margin). A real ball spin that is slower than that would rely on the cage
  slot alone and give B ≈ 2.6 (no detection).
- Below ~800 rpm, FTF falls under the 5 Hz grid and the B score rests on the spin slot alone.
