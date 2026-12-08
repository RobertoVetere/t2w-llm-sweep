# REASONING — iter1

## What I observed
- v1 (`t2w_base.HandNet`) only has a **B template**. The IR and OR rows of the score matrix are zero, so the IR and
  OR logits are always 0: v1 structurally cannot report an inner-race (or outer-race) fault. The field error is
  not a threshold problem, it is a missing detector.
- Envelope z-spectrum of the IR window (#0, 1730 rpm, kurtosis 8.5 vs ~3 for the healthy ones), band 1-3 kHz:
  BPFI (156 Hz) z=4.2, BPFI-1x z=2.9, BPFI+1x z=1.8, 1x z=5.1, 2xBPFI only 1.1. This is the textbook IR pattern:
  carrier at BPFI, amplitude modulated at shaft rate (defect passes through the load zone once per revolution),
  hence sidebands and a 1x line in the envelope. Higher BPFI harmonics are weak.
- Healthy windows: every template line has z <= 0.6 except 1x/2x (<= 1.4). Their dominant envelope line is
  ~115 Hz (~4x shaft) in the 3-6 kHz band (z 3-5), which is not a bearing frequency of this geometry
  (BPFO = 103 Hz, BPFI = 156 Hz, 2xBSF = 136 Hz) and falls outside all slot tolerances.

## What I changed (decision stage only; front end identical to v1)
1. **IR template** (logit 1). Lines BPFI, BPFI-fr, BPFI+fr, 1x, all from `fault_orders()` x shaft speed.
   Score per band = (1.0*z(BPFI) + 0.5*max(z(BPFI-fr), z(BPFI+fr)) + 0.5*min(z(1x), z(BPFI))) / 2.
   - max over the two sidebands: their relative amplitude depends on modulation phase, one is enough evidence.
   - min(1x, BPFI) (implemented as a - relu(a-b)): 1x supports IR only if the BPFI carrier is there; a 1x line
     alone (unbalance, misalignment, looseness) can contribute nothing, so no new false-alarm path via 1x.
   - weights 1 / 0.5 / 0.5: same "primary / secondary" convention v1 uses for 2xBSF vs BSF.
2. **OR template** (logit 3): BPFO 1.0, 2xBPFO 0.5, 3xBPFO 0.5 (normalised); no modulation term because the
   outer race is stationary in the load zone. v1 could never output OR either; this restores the class from
   physics. Not validated on data (no OR cases).
3. **Unchanged**: band-pass bank, envelope, Fourier, z-score, slot tolerance (1 % + 1 Hz), B template (identical
   B logits to v1 on all 6 cases), Normal logit = TAU = 3, max over bands.

No parameter was tuned on the cases: weights are the a-priori 1/0.5 convention and the threshold is v1's TAU.

## Expected results on these cases
| # | true | IR score | predicted |
|---|---|---|---|
| 0 | IR | 3.9 (Normal 3.0, B 0.87, OR 0.66) | IR |
| 1-5 | Normal | <= 0.35, B <= 0.37, OR <= 0.30 | Normal |

All 6 correct (balanced accuracy 1.0). Margin on the IR window is ~0.9 z: a weaker IR fault with no
shaft-rate modulation and BPFI z below ~4 would still be called Normal (conservative by design, keeps the
no-false-alarm record). Risks: OR detector untested; on another geometry the ~4x-shaft machine line could
fall near BPFO.

Analysis scripts: `analysis/zspec.py` (z at every fault line), `analysis/run.py` (runs iter1).
