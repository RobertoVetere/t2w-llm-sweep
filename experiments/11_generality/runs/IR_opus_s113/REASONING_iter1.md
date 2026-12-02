# REASONING iter1

## Observed
Analysed with `analyze.py` (v1's own envelope / z-score pipeline, read-out at kinematic lines).
- v1 has no IR template; its IR logit is a constant -10, so the IR window (21 mils, 1730 rpm) fell to Normal.
- The IR window does carry the textbook inner-race signature in the envelope spectrum:
  BPFI (156 Hz) z = 3.9 (1-3 kHz band) / 4.8 (3-6 kHz), 2xBPFI (312 Hz) z = 3.6 (1-3 kHz),
  and strong shaft-rate lines: 1x z = 4.3 / 5.8, 2x z = 8.0. BPFI +-1x sidebands are weak (<=1.4).
- Healthy windows: every IR-related line has z < 1.5. Their only strong envelope line is 4x shaft
  (~116 Hz, z up to 4.6 in the 3-6 kHz band) and 8x; these are far (>= 12 Hz) from any IR line.

## Changed
Added an IR template to the harmonic-sum layer and wired it to the IR logit (identity, like B and OR):
- BPFI (weight 1) and 2xBPFI (weight 1): the inner-race spall is hit BPFI times per revolution; the
  impulse train is non-sinusoidal so its 2nd harmonic is present. Same 1:1 rule as v1's OR template.
- 1x shaft (weight 0.5): the inner race turns with the shaft, so the defect sweeps through the load
  zone once per revolution and the impacts are amplitude-modulated at fr -> a 1x line in the envelope.
  Of the three bearing faults only IR is shaft-modulated (OR is stationary, B is modulated at FTF),
  so this is IR-specific supporting evidence. Half weight (same as the BSF fundamental in the B template)
  because 1x can also come from unbalance/looseness; alone it can give at most 20 % of the IR score.
- Weights normalised to sum 1 (weighted mean z), so the score competes against the same a-priori
  Normal threshold TAU = 3 as B and OR. Tolerance per line = 1 % + 1 Hz, as v1.
- All frequencies come from `t2w_base.fault_orders()` x rpm/60; nothing else changed. B and OR rows,
  filter bank, envelope and normalisation are byte-for-byte v1, so B/OR logits are identical to v1
  (verified on all 6 windows); the only new competitor on B/OR windows is the IR logit, which needs
  energy at BPFI/2xBPFI, lines that do not coincide with any B (BSF, 2BSF, 4BSF) or OR (BPFO, 2BPFO) line
  (closest pair: 2xBPFI 10.83x vs 4xBSF 9.43x, about 40 Hz apart).

## Expected result on these cases
Logits N/IR/B/OR:
- IR window #0: 3.00 / 3.86 / 0.94 / 0.00 -> IR (correct; margin 0.86 over Normal, from the 1-3 kHz band:
  (3.9 + 3.6 + 0.5*4.3)/2.5).
- Healthy #1-#5: IR score 0.22-0.44, all -> Normal (correct, no false alarms).
Expected 6/6, balanced accuracy 1.0.

## Risk / notes for later iterations
- The IR margin (0.86) is moderate; smaller IR faults (7 mils) or other loads may have weaker 2xBPFI.
  Candidate next step if they fail: include BPFI +-1x sidebands via a max over {BPFI-fr, BPFI, BPFI+fr}.
- 2x shaft (z = 8 here) was deliberately NOT used: it is the classic misalignment line and would create
  false IR alarms on healthy-but-misaligned machines.
