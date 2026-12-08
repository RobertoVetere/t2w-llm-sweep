# REASONING iter1

## Observed
- v1 (`HandNet`) only had a template for **B** (BSF harmonics). The IR and OR logits were constant 0,
  so v1 could never output IR or OR. The missed IR window was a missing-detector error,
  not a threshold error.
- I recomputed v1's per-band z-scored envelope spectrum (tools/ana.py). IR window (21 mil, 1730 rpm):
  - BPFI line (5.415 x fr = 156 Hz): z = 4.8 in band 3-6 kHz and 3.2 in band 1-3 kHz.
  - Shaft-rate modulation: 1x z = 5.4 (3-6 kHz) / 5.0 (1-3 kHz), 2x z = 7.4. This is the expected
    signature of an inner-race defect: it turns with the shaft through the load zone, so its impulse
    train is amplitude-modulated at 1x.
  - BSF z = 4.3 (1-3 kHz), which gives B = 1.2. Not enough to fire B because v1's B score averages
    2xBSF, 4xBSF and BSF.
- Healthy windows: all fault lines have z < 0.6 and 1x z < 1.4. The largest envelope line (z ~ 4.5) is a
  machine tone near 113-118 Hz in the 3-6 kHz band. It is not near any fault line at 1730-1797 rpm
  (BPFO ~ 104-107 Hz, BPFI ~ 156-162 Hz). Because it is there, a single-line detector carries risk.

## Changes
- Front end and B branch: same as v1, reused through `HandNet`. The B scores are identical on all 6 windows.
- New **IR** score per band = min(z(BPFI), 2 x max(z(1x), z(BPFI-1x), z(BPFI+1x))), then the max over bands.
  BPFI is the primary line. Shaft-rate modulation is the corroboration.
- New **OR** score per band = min(z(BPFO), 2 x z(2xBPFO)), then the max over bands. An outer-race defect is
  fixed in the load zone and gives sharp, unmodulated impacts, so harmonics are the corroboration.
  There is no OR data, so this rests only on that reasoning. Before this change OR could never be predicted.
- Threshold: v1's TAU = 3 stays as the Normal logit. Corroborating evidence only has to reach TAU/2. The
  primary line must still reach TAU, and two independent lines matching each other make a false alarm much
  less likely than one line alone (the probabilities multiply). This is also why the 115 Hz tone cannot
  trigger by itself.
- All frequencies come from `fault_orders()` x rpm/60. The bin tolerance is v1's (1 % + 1 Hz). No values
  were fitted.

## Expected on these cases (verified by running tools/run.py)
| # | true | logits N/IR/B/OR | pred |
|---|---|---|---|
| 0 | IR | 3.00 / 4.82 / 1.20 / 0.01 | IR |
| 1-5 | Normal | 3.00 / <=0.54 / <=0.32 / <=0.46 | Normal |
All 6 should be correct. IR margin is 1.8 z above TAU; the largest healthy IR score is 0.54.

## Risks / untested
- Untested: IR under rotating load, where 1x modulation may be absent. The 1-3 kHz band alone would only
  just pass (3.2), but the IR score is the max over bands.
- OR is not validated. An OR window where 2xBPFO is weak (z < 1.5) would still be classified Normal.
- When a fault window shows both BPFI and BSF lines, the larger z wins. B is unchanged from v1.
