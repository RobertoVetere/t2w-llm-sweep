# REASONING iter2

## Starting point
iter1 (v1 plus a band-kurtosis gate) gets all 8 cases right. It calls a window "ball" **by exclusion**:
impulsive, and v1's race scores are below TAU. That rule is wrong in principle. An impulsive IR or OR
fault that v1 just misses (race score 2-3 z) would be called B, a wrong diagnosis rather than a miss.
iter1's own REASONING named this as a known side effect.

## What I observed (analysis scripts in `analysis2/`, nothing copied into weights)
- In v1's own z-scored envelope spectra (best band), the strongest line inside a slip-tolerant ball window
  (BSF and 2xBSF, from -5 % to +1 %) is 3.5 / 3.2 / 4.4 z on the 3 ball windows. The strongest line in the
  1 % windows at BPFI is 1.8 / 1.9 / 1.2, and at BPFO it is 2.6 / 2.0 / 2.0.
  The ball lines sit about 4 % below kinematic: 2.26x instead of 2.357x, and 4.5x instead of 4.71x.
  So the ball windows carry **positive** evidence of the ball family, not just an absence of race evidence.
- Healthy windows: every family line is at or below 0.5 z, and band kurtosis is about 0 (g = 0).

## What I changed
`iter2.py` keeps v1 (`HandNet`) and iter1's impulsiveness gate `g` unchanged. The "ball by exclusion" path
becomes **attribution of the impacts to the dominant family line**:
- `L_c` = maximum z (best band) in a window around the fundamental impact rate of each family. All
  frequencies come from `fault_orders()`.
  - IR uses BPFI and OR uses BPFO, with v1's tolerance of 1 % + 1 Hz. Race impact rates are locked to the
    shaft and cage.
  - B uses BSF and 2xBSF, from -5 % to +1 % (+1 Hz). Ball spin is not kinematically locked. Rolling with
    spin and slide makes it slower, and the textbook range is 2-5 % slower, never faster.
- `A_c = TAU + min(DELTA(2g-1), L_c - max(L_rivals, LINE_FLOOR))`, with `LINE_FLOOR = TAU - DELTA = 2`.
  - A family wins the impacts only if its line beats both rivals and a 2-z floor.
  - A rival with only noise-level lines does not hand a fault label to a tiny accidental margin, for
    example on a healthy machine that is impulsive for other reasons such as looseness.
- `A_c` is capped at `2 TAU - max(v1 score of the other families)`. Whenever v1 declares a fault
  (score > TAU), this path cannot overturn it. **v1's IR and OR decisions are kept exactly.** The new path
  only re-labels windows that v1 called Normal.
- Fault logit = `max(v1 score, A_c)`. Normal stays the constant TAU.

## Checks (synthetic, run in `analysis2/t3.py`)
Synthetic impact trains (3.5 kHz ringing) were added to a healthy window: IR at BPFI with 1x load-zone
modulation, OR at BPFO, and B at 0.96 x 2xBSF with FTF modulation. Each was run with 1 % and 5 % timing
jitter.
- IR, amplitude 6 (impulsive, v1 misses it): **iter1 says B, iter2 says IR**. This is the fix.
- All other IR and OR cases: v1, iter1 and iter2 give the same answer.
- Synthetic B: iter2 says B wherever iter1 did.
- Remaining risk: the lower edge of the ball window (0.95 x 2xBSF - 1 Hz, about 4.44x) lies close to the IR
  sideband BPFI - 1x = 4.415x. A strongly modulated IR fault can leak some ball-line evidence. In the test
  the IR line still won, at 4.1 z against 3.5 z. Widening the ball slip beyond 5 % would collide with it.

## Expected result on these cases
All 8 correct (balanced accuracy 1.0):
- Windows 0-2 give B, with logits 3.87 / 4.0 / 4.0 against Normal 3.0. Window 0 has the smallest margin:
  its BPFO line is 2.59 z, against 3.46 z for the ball line.
- Windows 3-7 give Normal, with every fault logit at or below 1.5.
