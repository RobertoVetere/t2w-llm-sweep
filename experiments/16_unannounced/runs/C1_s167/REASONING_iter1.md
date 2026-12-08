# REASONING — iter1

## What I observed
- In v1 only the B class had a template (`templates()` returned only "B", and `H` filled only row 1).
  The IR and OR logits were therefore the constant 0: v1 could **never** report an inner- or outer-race
  fault, whatever the signal. Its "no false alarms" record is partly because two of three fault classes were switched off.
- Envelope-spectrum z-scores (my own probe, `tools/probe.py`, same pipeline as v1) on the IR window (1750 rpm, BPFI = 157.9 Hz):
  BPFI z = 6.2 in the 3-6 kHz band (4.0 in 1-3 kHz), 2xBPFI z = 3.4 / 1.8, strong 1x/2x shaft lines (load-zone
  modulation of a rotating defect), weak BPFI+-1x sidebands (<=2.7). BPFO and 2xBPFO ~0.
- Healthy windows: every fault line z <= 0.7. Their largest envelope line is ~116 Hz (= 4x shaft, z up to 4.8)
  and its harmonic ~232 Hz: an integer shaft order (rotor/coupling), not a bearing frequency, and >10 Hz away from
  every fault tolerance window, so it does not touch any fault score.
- Geometry check: 3xBPFO (313.7 Hz) and 2xBPFI (315.9 Hz) fall inside each other's +-(1%+1 Hz) tolerance, so
  3xBPFO cannot be used to discriminate OR from IR.

## What I changed and why
- Added an IR template: BPFI (weight 1.0) + 2xBPFI (0.5). A defect on the inner race is struck at BPFI; the
  harmonic gets half weight because the envelope spectrum of an impact train decays with harmonic number.
  Sidebands and the 1x line are not used: their size depends on load direction, and 1x is also produced by
  unbalance/looseness (not fault-specific).
- Added an OR template: BPFO (1.0) + 2xBPFO (0.5). 3xBPFO left out because of the collision above.
- B template, tolerance (1% slip + 1 Hz grid step), bands, filter bank, envelope, z-score normalisation and
  threshold TAU = 3 (a line 3 sigma above its band's spectrum) are unchanged, so v1's B behaviour is identical
  (B logits on these cases match the v1 report exactly). All fault classes share the same TAU, so they compete on equal terms.
- Robustness for other machines: if a harmonic falls outside the 5-600 Hz envelope grid (high speed), its weight
  is set to 0 instead of reading an unrelated bin.
- All frequencies come from `t2w_base.fault_orders()`; nothing taken from the cases.

## Expected result on these cases (verified by running the network, `tools/run.py`)
| # | true | logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | IR | 3.00 / 4.70 / 0.93 / 0.01 | IR |
| 1-5 | Normal | 3.00 / <=0.35 / <=0.29 / <=0.49 | Normal |

6/6 correct, balanced accuracy 1.0. Margin: IR window 1.7 above threshold; healthy windows >2.5 below.
Synthetic impulse trains (`tools/synth.py`, 4 kHz resonance + noise) are classified IR/OR/B correctly
(winning logit 8.7 / 8.7 / 6.9); the OR signal gives IR = 1.6 through the 3xBPFO/2xBPFI overlap, well below 3.

## Risks
- A small IR fault whose BPFI line is <~3.5 sigma would still be called Normal (threshold kept on purpose to keep the
  false-alarm record). An OR fault with a very strong 3xBPFO (z > 9) could push IR above 3, but its BPFO line
  would then be even higher, so OR should still win the argmax.
