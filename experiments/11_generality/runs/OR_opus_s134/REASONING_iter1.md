# REASONING iter1: adding an outer-race detector

## What I saw
- v1 has no OR template, and its OR logit is fixed at -10, so it can never predict OR. The OR window (#0, 7 mils, 1750 rpm) came out Normal because no IR/B score reached TAU = 3.
- I checked the OR window's z-scored envelope spectrum (analysis script `check_iter1.py`, plus an inline inspection). In the 1–3 kHz band the strongest lines are at 105 Hz, which is 3.60 shaft orders (BPFO = 3.585), with z = 10.1, and at 210 Hz, which is 2xBPFO, with z = 5.1. The 3–6 kHz band also shows BPFO, with z = 7.5. There are no shaft sidebands. That fits physics: the defect is stationary, so there is no modulation. The observed line is 0.4 % above nominal, which is inside v1's 1 % speed tolerance.
- Healthy windows: z at BPFO is about 0.1. Their largest line is about 3.95 orders (114–116 Hz, z ≈ 4) in 3–6 kHz. That is about 10 Hz away from BPFO and outside every OR slot.

## What I changed
Only one thing changed. I added a third template, OR, and the OR logit now reads it with unit gain, the same as IR and B. The front end, the IR/B templates and TAU are unchanged.
- **OR template:** 1xBPFO with weight 1.0 and 2xBPFO with weight 0.5, both from `fault_orders()`.
  - The fundamental gets the most weight because an outer-race defect produces an unmodulated impulse train. Its envelope comb decays with harmonic number.
  - 2xBPFO gets half weight because, for the 6205 geometry, it lies 0.1 orders from 3xBSF (about 3 Hz). That is inside the main lobe of the 0.5 s Hann window, so a ball fault could leak into it.
  - 3xBPFO is left out on purpose. It lies 0.075 orders from 2xBPFI, the strongest second line of an inner-race fault, so including it would make IR faults vote for OR.
- **Guard on OR slots:** each OR slot's tolerance is v1's tolerance (1 % + 1 Hz), capped at half the distance to the nearest line of another fault type. Those lines are n·BPFI, n·BPFI±1 and ±2 shaft orders, and n·BSF, for n = 1..4. The cap is never smaller than the 1 Hz grid step. All of these lines are computed from `fault_orders()` and rpm, so the guard moves with geometry and speed. With the current geometry it only narrows the 2xBPFO slot (±1.5 Hz instead of ±3.1 Hz).
- **Threshold:** unchanged. Normal = TAU = 3, so OR must reach a 3-sigma comb score, the same rule as for the other faults.

## How v1's IR and B behaviour is kept
The IR and B scores are computed exactly as in v1. On this geometry the OR slots are kept away from BPFI and its sidebands, 2xBPFI and the BSF harmonics. The only possible cross-talk is 3xBSF leaking into the 2xBPFO slot, and that slot carries only 1/3 of the OR score. A ball fault would need z ≥ 9 at 3xBSF alone, and also need to beat its own B score, before it could be mislabelled as OR.

## Expected result on these 6 cases (checked by running the network)
| # | true | iter1 logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | OR | 3.00 / 0.79 / 0.27 / **8.41** | OR |
| 1–5 | Normal | OR score 0.06–0.37 (all < 3) | Normal |

6 out of 6 correct, so balanced accuracy is 1.0. The OR window clears the threshold by a wide margin (8.4 against 3). The healthy windows stay far below it, so no new false alarms are introduced.
