# REASONING — iter1

## What I observed
- In v1 (`t2w_base.HandNet`), `templates()` only defines class **B**. The `harm` matrix fills row 1 (B) only, so the
  IR and OR logits are always the constant 0. v1 **cannot** output IR or OR whatever the signal. Its record of "no false
  alarms" partly comes from this.
- The IR window (7 mil, 1750 rpm) has a very clear envelope line at **BPFI**: z = 10.0 (band 1-3 kHz), 8.9 (3-6 kHz),
  and also at 2xBPFI (z 4.7 / 5.8). The 2x-shaft line is also high (z ≈ 3.7), which fits the shaft-rate modulation
  typical of inner-race defects.
- The 5 healthy windows have z ≤ 0.4 at every fault line (BPFI, 2xBPFI, BPFO, 2xBPFO, 4xBPFO, BSF family).
  So a threshold of 3 leaves a wide margin on both sides.

## What I changed (file `iter1.py`, class `Net(rpm)`)
1. **IR template** added: BPFI (weight 1) and 2xBPFI (weight 0.5). An impact at a localised defect gives a line at the
   fundamental and harmonics that get weaker.
2. **OR template** added: BPFO 1, 2xBPFO 1, 3xBPFO 0.5, 4xBPFO 0.5. An outer-race defect sits still in the load zone,
   so its impact train is the most periodic one and gives a stable harmonic series.
3. **Collision rule** (`clean_templates`): a harmonic is dropped if its search window (±(1 % + 1 Hz)) overlaps a
   harmonic window of another class. Otherwise one peak would vote for two classes. This uses only `fault_orders()`
   and rpm, so it adapts to other bearings. For the 6205, 2xBPFI (10.83x) and 3xBPFO (10.75x) collide, so both are dropped.
   The final templates are IR = {BPFI}, OR = {BPFO, 2xBPFO, 4xBPFO} and B = unchanged. If a class loses every line,
   it keeps its fundamental.
4. These parts are **unchanged** from v1: the front end, the per-band z-score, the B template and weights, the
   Normal logit TAU = 3, and the max over bands. So v1's behaviour on B faults and on healthy windows is preserved
   exactly: the B logits are identical to v1's on all 6 cases.
- All frequencies come from `t2w_base.fault_orders()`. Nothing was fitted. No case statistic is used in the weights.

## Expected result on these cases
Checked by running the network:

| # | true | iter1 logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | IR | 3.00 / 10.04 / 0.32 / 0.28 | IR |
| 1-5 | Normal | 3.00 / ≤0.24 / ≤0.37 / ≤0.25 | Normal |

That gives 6/6 (balanced accuracy 1.0). The IR window's margin over TAU is about 7 z-units, and every healthy
window is at least 2.6 z-units below TAU.

## Risks and what has not been tested
- No OR examples exist. The OR template follows physics, but it is unvalidated. With z ≈ 0.1-0.4 on healthy windows,
  it should not cause false alarms.
- When IR and OR are both present, the larger weighted z wins. Combined faults are not modelled.
- With a heavily modulated IR (lines spread into ±1x sidebands), the line at BPFI itself may weaken. Sideband
  evidence (BPFI ± 1x) is a candidate for a later iteration if such an error appears.
