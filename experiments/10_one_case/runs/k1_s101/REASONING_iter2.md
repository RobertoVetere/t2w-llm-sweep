# REASONING iter2

## What I observed
- iter1 already classifies all 6 cases correctly (report_iter1: balanced accuracy 1.00), with large margins:
  - Ball window: maximum band kurtosis 32.5 (1-3 kHz) and 8.1 (3-6 kHz). Full impulsive belief needs only K1 = 9.
  - Healthy windows: maximum band kurtosis 3.43-3.64, well below the ramp start K0 = 6.
- I re-checked the envelope spectrum of the ball window at fine resolution. Its strongest line is at 5.40x shaft, which is BPFI, z = 5.0. Other peaks are at 3.44x (near BPFO), 7.15x (2xBPFO) and about 8.8x / 10x. There is still no 2xBSF (4.71x) line and no FTF line.
  - This confirms iter1's picture: the ball impacts are smeared across the envelope spectrum and partly land on race frequencies.
  - The ball window's v1 OR score is 2.83, only 0.17 below TAU. Ball windows can therefore push race scores close to the detection threshold by smearing alone.
  - I found no ball-specific periodic signature in this window that would justify a new feature.
- Healthy envelope spectra are dominated by shaft harmonics (1x, 2x, ~12.3x), as before.

## Problem with iter1 (not visible on these cases)
iter1 penalised the impulsive ball logit softly: `I*(TAU+M) - KAPPA*relu(race-TAU)` with KAPPA = 2.
Consider an impulsive inner- or outer-race fault whose v1 race score falls in (TAU, TAU+1/6) = (3, 3.17). v1 labels it correctly as IR/OR, but iter1 relabels it B. This breaks the requirement that v1's behaviour on IR/OR be preserved, and race spalls are exactly the faults that are both impulsive and periodic.

## What changed (iter2.py)
- The soft KAPPA penalty is replaced by a hard gate on v1's own a-priori threshold:
  `B = max(v1_B, I*(TAU+M) * 1[max(IR,OR) < TAU])`.
- Physical argument: a race line at or above TAU is a specific, periodic explanation of the impacts, because a race spall is struck at a strictly regular BPFI/BPFO rate. Kurtosis only shows that something is struck; it cannot say what. The aperiodic-impulse ball hypothesis may therefore only explain windows that no race line explains, which are the windows v1 calls Normal.
- Consequence, which holds by construction: whenever v1 reports a race fault (race score >= TAU), iter2's argmax is identical to v1's. The ball path only changes windows that v1 labelled Normal.
- Everything else is unchanged from iter1:
  - Kurtosis ramp K0 = 6, K1 = 9, from Gaussian and impact-train arguments.
  - M = 0.5.
  - All fault frequencies come from `fault_orders()` via v1's templates.
  - No new numeric parameter: the gate threshold is v1's TAU.

## Expected result on these cases
All 6 are correct (verified by running iter2):
- Ball window: race score 2.83 < TAU, so the gate is open. Logits are N/IR/B/OR = 3.00 / 1.57 / 3.50 / 2.83, predicted B.
- 5 healthy windows: I = 0, so logits are identical to v1 and the prediction is Normal.
- Balanced accuracy is 1.0.

## Remaining risks
- A ball window whose smeared energy pushes a race score above TAU will now be labelled IR/OR, which is what v1 would also say. This is the accepted price of preserving v1 on race faults.
- Impulsive IR/OR windows that v1 misses (race < TAU) still go to B instead of Normal. They were wrong before and are still wrong.
- Non-bearing transients (looseness, electrical spikes) on a healthy machine could still trigger B. No evidence here supports a guard against them.
- After this change I see no further modification with a physical justification that these 6 cases can support. If the next iteration brings no new kind of error, STOP is appropriate.
