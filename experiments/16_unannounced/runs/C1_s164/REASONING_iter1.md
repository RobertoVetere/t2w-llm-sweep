# REASONING — iter1

## What I observed
- In v1 only the ball (B) template existed. `H` had one non-zero row (B) and the IR and OR logits were
  always 0. That means v1 could **never** report IR or OR, whatever the signal. The field error (IR, 21 mils,
  classified Normal) is a direct result of this.
- The IR window's envelope spectrum (my own analysis script, same chain as the network) shows z = 4.7
  at BPFI (155-156 Hz = 5.41x) in band 3-6 kHz and z = 3.4 in band 1-3 kHz, z = 3.8 at 2xBPFI (band 1-3 kHz),
  and strong shaft harmonics (1x z = 5.5, 2x z = 7.4). The +-1x sidebands of BPFI are weak (z <= 1.3).
- The healthy windows have every fault line at z < 1. Their largest peaks are at about 3.95x shaft
  (114-116 Hz, z 3-4.8 in band 3-6 kHz) and at about 7.9x, which match no bearing frequency, and at 1x/2x shaft (z <= 1.8).
- For the 6205 geometry, 2xBPFI (10.83x) and 3xBPFO (10.75x) are about 2 Hz apart at 1730 rpm, inside each other's
  search windows. The IR window shows z = 3.8 there, so an OR template that included 3xBPFO would gain false evidence.

## What I changed and why
1. **IR template**: BPFI (weight 1), 2xBPFI (0.5), BPFI +- 1x shaft (0.25 each). The inner race turns with the shaft, so the
   defect moves in and out of the load zone. This amplitude modulation creates sidebands at the shaft rate.
   Harmonics decay because the envelope detector acts as a low-pass filter and the impacts jitter.
2. **OR template**: BPFO (1), 2xBPFO (0.5), 3xBPFO (0.25). There are no shaft sidebands because the outer race is stationary.
3. **Ambiguity rule** (computed from `fault_orders()` and the speed): a non-fundamental line whose search window
   (+-(1 % + 1 Hz)) overlaps any line of another class is removed from every template that contains it.
   With this geometry, 2xBPFI and 3xBPFO are removed. The B lines are not affected.
4. **Normalisation for IR/OR: by the fundamental's weight.** v1's decision rule is "a fault line at z > TAU = 3".
   A single fundamental at TAU is therefore already enough, and harmonics and sidebands only add evidence. Healthy
   noise lines sit at z of about 0.3, so the added terms (total weight 0.5 relative) raise the noise score by only about 0.2.
5. **B is unchanged** (same lines, weights and normalisation by the sum). The B logits are identical to v1's
   on all 6 cases (checked). TAU, the filter bank, the envelope and the z-score are unchanged.
6. The shaft harmonics (1x, 2x) are **not** used as evidence of a fault. They also appear in healthy machines
   (unbalance, misalignment) and are not specific to any bearing element.

## Result on these cases (run, not only expected)
| # | true | iter1 logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | IR | 3.00 / 5.18 / 0.97 / 0.37 | IR |
| 1-5 | Normal | 3.00 / <=0.50 / <=0.37 / <=0.92 | Normal |

All 6 correct (balanced accuracy 1.0). The IR margin is 2.2 over TAU. The largest fault score on a healthy window is 0.92 (OR, case 4),
so no false alarm. B behaviour is preserved exactly. OR behaviour is new and has no examples to check it against. It fires only on
BPFO-family lines at z of about 3 or more.

## Risks
- IR relies mainly on the fundamental. A machine where an IR fault shows only sidebands or harmonics would be missed.
- The healthy 3.95x peak (about 115 Hz) is not a bearing line here. For a different geometry, the ambiguity rule does not
  protect against non-bearing peaks that happen to coincide with a fault line.
