# REASONING iter1

## Observed
- v1 has no OR detector: OR logit is a constant -10, so the OR window (#0, 14 mils, 1750 rpm) fell to Normal.
- Envelope z-spectra of window #0 (analysis script `tools/probe.py`): clear line at BPFO
  (3.585 x 29.17 Hz = 104.6 Hz) in band 1-3 kHz, z = 3.3 (z = 2.2 in 3-6 kHz). Harmonics 2x..5x BPFO
  are essentially absent (z <= 1.1). No +-1x shaft sidebands -> consistent with a stationary
  (outer-race) defect.
- Healthy windows: z at BPFO <= 0.5 in every band. Their dominant line is 4x shaft (~116 Hz, z up to 4.6),
  11.6 Hz away from BPFO, far outside the 1 % + 1 Hz tolerance window (~2 Hz).

## Changed
- New `Net(rpm)` in `iter1.py` wraps v1 unchanged (Normal/IR/B logits bit-identical to v1, verified).
- Added OR branch on the same z-scored envelope spectra: one-hot bin selection around k x BPFO
  (tolerance 1 % slip + 1 Hz, as v1), max inside window, progressive harmonic sum
  max(z1, mean(z1,z2)), max over bands. OR logit = that evidence, competing with Normal = TAU = 3
  (same a priori threshold as IR and B).
- Why a progressive sum instead of v1's weighted mean: slip jitter smears harmonic k k-times more,
  so the fundamental is the most reliable OR line; a mean over harmonics dilutes it (with 1x+2x
  weights 1/1, window #0 would score (3.3+0.4)/2 = 1.9 < 3 and still be missed).
- Harmonics that overlap IR/B lines (BPFI 1..3x, BPFI+-1x shaft, BSF 1..6x) are dropped automatically
  to preserve IR/B behaviour. For the 6205: 2x BPFO ~ 3x BSF, 3x BPFO ~ 2x BPFI, 4x BPFO ~ 6x BSF,
  so only the BPFO fundamental is used. All frequencies come from `fault_orders()`.
- IR/B: their logits are untouched; the OR slot (BPFO +-2 Hz) does not contain any IR/B template
  line or nearby IR/B harmonic, so an IR/B fault should not raise OR (residual risk: unrelated
  lines near 3.585 orders, e.g. 3.5x shaft looseness, are ~2.5 Hz away, just outside the window).

## Expected on these cases
6/6 correct (balanced accuracy 1.0):
- #0 OR: logits N/IR/B/OR = 3.00 / 0.69 / 0.75 / 3.34 -> OR. Margin is small (0.34 z); it rests on the
  fixed TAU = 3, not on any value tuned to this case.
- #1-#5 Normal: OR evidence 0.14-0.40 << 3 -> Normal (no false alarm introduced).

## Weakness / next ideas
- The OR margin is thin. Physically sound sensitivity gains for a later iteration: combine the
  1-3 kHz and 3-6 kHz bands (same structural resonance region; z 3.3 and 2.2 at BPFO here), or a
  tighter, slip-aware window. Not done now to avoid choosing parameters by looking at this one case.
