# REASONING iter1

## What I observed
- In the missed ball-fault window (21 mils, 1750 rpm), the envelope spectrum does **not** show the ball-fault
  frequencies: z(BSF) ~ 2, z(2xBSF) ~ -0.4 in every band. The strongest lines are scattered (orders 1.17, 1.99,
  4.5, 5.4...), so they don't match any one fault template. v1's B score is 0.38, far below TAU = 3.
- The time signal is very different from healthy, though. Kurtosis of the band-passed signal (computed with
  v1's own filter bank, |s|^4 / |s|^2^2):
  - ball window: 16.6 / 16.0 / 7.4 / 7.2 / 5.4 (bands 1-3, 3-6, 6-10, 10-16, 16-22 kHz)
  - 5 healthy windows: at most 3.5 in every band (Gaussian noise gives 3)
  - RMS is also about 4x higher (0.24 vs 0.063), but RMS depends on the machine and sensor, so I don't use it.
- Physics: a spalled ball hits the races in an irregular way. It rolls in and out of the load zone, spins on
  different axes, slides inside the cage pocket, and strikes the inner and outer race alternately. So the impacts
  are strong but not periodic at BSF. This matches the textbook statement that ball faults are the hardest to see
  in the envelope spectrum. What is left is impulsiveness: high kurtosis with no explaining periodicity.

## What I changed (iter1.py)
- I kept v1 unchanged as a submodule (`HandNet`). Its IR, OR and Normal logits are untouched, and all fault
  frequencies still come from `fault_orders()` through `templates()`.
- I added an impulsiveness branch that reuses v1's filter bank. It takes the kurtosis of each resonance band
  from 1 to 16 kHz (16-22 kHz is excluded: it sits near the anti-alias edge and is mostly sensor or electrical
  noise), then the maximum over bands, then a ramp `imp = clamp((K - 5)/(8 - 5), 0, 1)`.
  - K_LO = 5 = Gaussian (3) + 2, the usual condition-monitoring margin for non-Gaussian healthy noise.
  - K_HI = 8: a signal that is "on" only a fraction D of the time has K ~ 3/D, so K = 8 means the energy is
    concentrated in less than about 40% of the time. That is impact-dominated.
- New B logit = `max(v1 B score, TAU + M_IMP*(2*imp - 1) - G_EXPL*relu(max(sIR, sOR) - TAU))`, with M_IMP = 1
  (one z-unit, the scale of the envelope scores) and G_EXPL = 10.
  - With no impulsiveness, the branch gives TAU - 1. That is below Normal, so no ties and no new false alarms.
  - It crosses Normal at K = 6.5 and reaches TAU + 1 at K >= 8.
  - The explanation gate: IR and OR faults are impulsive too, but their impacts are periodic. As soon as v1
    finds a BPFI or BPFO line above TAU + 1/11 (about 0.09), the impulses count as explained by the race defect
    and IR or OR wins. So v1's IR and OR decisions are kept, except in the tiny band TAU < s < TAU + 0.09.
  - Check on a synthetic periodic outer-race impact train (not from the cases): the output is still OR
    (OR = 8.3, B = 0.15).

## Expected results on these cases
All 6 correct (I ran it):

| # | true | pred | logits N/IR/B/OR | max kurtosis |
|---|---|---|---|---|
| 0 | B | B | 3.00 / 1.76 / 4.00 / 1.99 | 16.6 |
| 1-5 | Normal | Normal | 3.00 / ~0.1 / 2.00 / ~0.2 | <= 3.5 |

## Risks / side effects for other machines
- An IR or OR fault whose envelope line stays below TAU but which is impulsive (K > 6.5) will now be called B,
  where v1 called it Normal. It was wrong before and is still wrong, but the error is now a fault-type confusion
  rather than a missed detection.
- A healthy machine with isolated knocks (loose parts, impacts unrelated to the bearing) would raise kurtosis
  and could cause a false B alarm. A later iteration could require the impulses to repeat (for example, a
  rectified-envelope kurtosis computed over sub-windows) to reject one-off shocks.
- Kurtosis does not depend on scale, speed or geometry, so the branch transfers unchanged to other machines.
