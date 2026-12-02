# REASONING iter2

## What I observed
- iter1 already classifies all 8 cases correctly (report_iter1.md, check_iter1.json). I re-ran it (`analysis/run.py`)
  and the spectral-energy analysis (`analysis/a2.py`). The physical picture has not changed:
  - Ball windows: 85-93% of the energy sits in 2-4 kHz (an impact-excited resonance). HF/LF ratio R = 12.5 / 12.8 / 19.0 dB.
  - Healthy windows: R = 2.9-3.7 dB. Rotor-running level (velocity RMS 10-1000 Hz) is 0.15-0.17 mm/s in all 8 windows.
  - 7-mil ball windows are not impulsive (crest factor 4.0, the same as healthy). So the HF-excess gate stays the
    right primary evidence. No envelope line at BSF/2xBSF is reliable (v1 s_B = 0.5-1.8).
- iter1 has two weak points in how it decides between B and IR/OR. Neither shows up as an error on these cases:
  1. **The IR/OR-vs-B rule used an ad-hoc offset.** With the gate open, the B logit was floored at TAU - 0.1 = 2.9, so an
     OR/IR envelope score of 2.91 (below v1's own 3-sigma criterion) would beat B. In the ball windows v1's
     sub-threshold OR score is already 2.1-2.5 (ball impacts that land on the outer race in the load zone partly repeat at
     BPFO). That left a margin of only 0.4 on case #1. The 0.1 had no physical meaning.
  2. **iter1 changed v1's logits even when the gate was closed.** On healthy windows the B logit went from v1's value to
     2.9, so a normal window was only 0.1 logit away from a B call. The argmax was unchanged, but any later
     calibration or combination that uses the logits would see a near-alarm on every healthy window.

## What I changed (iter2.py)
- The gate is unchanged: same 1 kHz complementary FIR split, same R0 = 7 dB, same KAPPA = 1 logit/dB.
- The decision rule now has a gate opening `g = clamp(A / A_OPEN, 0, 1)`, with A_OPEN = 1 dB (1 logit unit, about the
  trust resolution of a broadband amplitude ratio). The rule is `B = max(s_B, g*TAU) + A`; IR, OR and Normal are as before.
  - Gate closed (R <= 7 dB): g = 0, so **all logits are exactly v1's** (checked: identical on the 5 healthy windows).
  - Gate open (R >= 8 dB): the window is faulty. It is IR or OR only if v1's envelope test passes **by v1's own
    criterion** (s > TAU = 3 z). Otherwise it is B, because ball faults by physics give the least periodic impact train.
    The arbitrary EPS = 0.1 is gone.
  - Between 7 and 8 dB the floor ramps from 0 up to TAU. A fault is declared once A(TAU + 1) > TAU, which is R > ~7.75 dB.
- No new fault frequency is used. All fault frequencies still come from `t2w_base.fault_orders()` through v1's templates.

## Preservation of IR/OR (by reasoning)
- Anything v1 called IR/OR/B (score > TAU and highest) keeps its label. All fault logits shift by the same A, and the B floor
  g*TAU <= TAU is below the winning score.
- Gate closed: output identical to v1, so v1's "no false alarms" property is inherited exactly.
- Trade-off compared with iter1: an IR/OR fault whose envelope score lands in (2.9, 3.0] with the gate open was labelled IR/OR
  by iter1 and is labelled B by iter2. That band is 0.1 z wide, so the effect is negligible. iter2 is the version consistent
  with v1's own criterion.
- Remaining risks, the same as in iter1: an IR/OR fault that v1 misses but that has high HF energy becomes B (an alarm,
  with the wrong type). A machine whose healthy HF/LF ratio is naturally > 7 dB (gearbox, pump cavitation, a very smooth
  rotor) would give false B alarms, so R0 should be checked on a new machine's healthy baseline.

## Expected result on these cases
All 8 correct (checked with `analysis/run2.py`, and at rpm 1730/1750/1772/1797):
- B windows #0-#2: B logit 8.79 / 8.51 / 15.04 against the best other logit, OR, at 7.91 / 8.01 / 13.38. The B-vs-OR margin
  is now TAU - s_OR = 0.88 / 0.50 / 1.66 (was 0.78 / 0.40 / 1.56).
- Normal windows #3-#7: identical to v1 (Normal 3.0, best fault logit <= 0.4).

The improvement is in robustness and physical consistency, not in accuracy on these cases, which was already 8/8.
There is no further physically motivated change I can make from these 8 windows. They contain no IR/OR examples, and the
ball signature is not periodic enough to add positive B evidence (BSF/FTF lines z < 3) without the false-alarm risk that
iter1 documented (healthy windows reach z 3.5-4.5 at random orders in 16-22 kHz). If the next iteration brings no new
errors, the loop should stop.
