# REASONING iter1

## What I observed
- In `t2w_base.HandNet`, `templates()` only defines class **B**, and the scoring loop only
  fills the B row. The IR and OR logits are the constant 0, so v1 can never report IR or OR,
  whatever the signal. v1's "never a false alarm" came from this, not from good detection.
- Envelope spectrum (z-score per band) of the IR window (1750 rpm, BPFI = 157.9 Hz):
  z at BPFI = 9.6 / 8.8 / 2.9 in bands 1-3 kHz / 3-6 kHz / 6-10 kHz, and z at 2xBPFI =
  4.7 / 5.9 / 1.7. Shaft sidebands BPFI +/- 1x are weak (z <= 1.2). The fault is clearly in
  the data; v1 just had no line to look at it.
- The 5 healthy windows: z <= 0.5 at every fault line (BPFI, 2xBPFI, BPFO, 2xBPFO, BSF, 2xBSF,
  4xBSF). Their largest envelope peak (z 3.6-5.1, band 3-6 kHz) is at ~116 Hz = 4x shaft, a
  machine (not bearing) line, far from any fault window.

## What I changed (`iter1.py`, class `Net(rpm)`)
1. **IR template**: BPFI (weight 1.0) + 2xBPFI (weight 0.5). An inner-race spall is hit once per
   ball pass; short impacts give harmonics, the second being weaker.
2. **OR template**: BPFO (1.0) + 2xBPFO (1.0). A stationary outer-race spall in the load zone gives
   very regular impacts with a strong second harmonic. No OR examples exist: this is by physics only.
3. **B template unchanged** (2xBSF, 4xBSF, BSF with v1 weights). B logits are bit-identical to v1 on
   all 6 windows (0.31, 0.02, 0.12, 0.10, 0.07, 0.13).
4. **Ambiguity guard** (`usable_lines`), for portability to other geometries/speeds: a harmonic
   (n >= 2) is dropped if it leaves the 5-600 Hz grid, if its search window overlaps a line of
   another class (would count for two classes, e.g. 2xBPFI vs 3xBPFO), or if it sits on an integer
   shaft order (healthy machines show k x shaft lines, as seen here at 4x). Each class always keeps
   its main line. With the 6205 geometry at 1730-1797 rpm nothing is dropped.
- Unchanged: filters, envelope, spectrum, z-score, line tolerance (1 % + 1 Hz), class score =
  weighted mean z of its lines, Normal logit = TAU = 3 (fixed a priori). No threshold was tuned.
- All orders come from `t2w_base.fault_orders()`; nothing hard-coded.

## Expected result on these cases
| # | true | iter1 logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | IR | 3.00 / 7.93 / 0.31 / 0.14 | IR |
| 1-5 | Normal | 3.00 / <=0.25 / <=0.13 / <=0.32 | Normal |

6/6 correct, balanced accuracy 1.0. Margins: IR score 7.9 vs TAU 3; healthy fault scores <= 0.32.

## Risks / not testable here
- OR template never seen on data; a 2xBPFO that is weaker than assumed lowers the OR mean
  (fundamental alone at z 6 still gives OR >= 3).
- Averaging harmonics means an IR fault showing only BPFI needs z >= 4.5 at BPFI to exceed TAU.
