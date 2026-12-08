# REASONING — iter1

## What I observed
- Reading `t2w_base.HandNet`: the template layer only defines class **B** (2xBSF, 4xBSF, BSF).
  The rows of the harmonic layer for IR and OR are all zeros, so the IR and OR logits are the
  constant 0 and can never beat the Normal logit (constant TAU = 3). v1 could not output IR for
  any input: the missed inner-race fault is a structural gap, not a threshold problem.
  ("Never raised a false alarm" follows from the same fact: only B could ever fire.)
- Envelope spectra of the 5 healthy windows (separate script `analyse_iter1.py`):
  the only clear lines are ~114-116 Hz (≈4x shaft, z ≈ 3.4-5.3 in the 3-6 kHz band) and its
  2nd harmonic ≈232 Hz, plus weak 1x/2x shaft in 1-3 kHz. Nothing near BPFI (5.415x ≈ 156-158 Hz),
  BPFI±1x (≈127-129 / 185-187 Hz) or 2xBPFI (≈312-316 Hz). Bands above 10 kHz are essentially empty.

## What I changed
- Added an **IR template** (all lines from `fault_orders()`):
  BPFI (weight 1), 2xBPFI (0.5), BPFI-1x (0.25), BPFI+1x (0.25), normalised to a weighted mean of
  the per-line max z-score, same tolerance as v1 (1 % speed/slip + 1 Hz grid).
  Physics: an inner-race defect rotates with the shaft, is struck at BPFI and passes through the
  load zone once per revolution → amplitude modulation at 1x → sidebands at BPFI±1x with
  amplitude m/2 of the carrier (m ≈ 0.5 assumed); short impacts give a slowly decaying comb, so
  2xBPFI ≈ half the fundamental. Weights ∝ expected amplitude (matched filter). Sidebands are
  low-weighted so a lightly loaded bearing (no modulation) is still detected from the BPFI comb.
  A first version with sideband weight 0.5 was rejected on reasoning plus a synthetic check: it
  diluted the score so a clear BPFI comb (z 4.3 / 3.5) without strong sidebands stayed below TAU.
- The IR score goes into the IR logit with the same rule as B: fault if weighted mean z > TAU = 3.
- Everything else is unchanged (filters, envelope, Fourier, z-score, B template and weights,
  TAU, head). The B logit is bit-identical to v1 on all 5 cases, so v1's B behaviour is preserved.
- No line overlap: within tolerance, IR lines (4.415x, 5.415x, 6.415x, 10.83x) are separated from
  B lines (2.357x, 4.713x, 9.427x) and from the healthy 4x/8x lines seen here.
- OR is still not modelled (logit 0), as in v1. It is the next obvious gap (BPFO, 2xBPFO; avoid
  3xBPFO = 10.75x, which overlaps 2xBPFI).

## Checks (not fits)
- Healthy cases: IR score 0.07-0.22 (threshold 3), B score unchanged 0.13-0.29 → all Normal.
- Synthetic IR (impacts at BPFI, 50 % 1x modulation, 4 kHz ringing, added to healthy case 0):
  v1 always says Normal; iter1 gives IR at moderate/strong amplitude (score 3.3 at 3x the healthy
  RMS peak, 7.0 at 15x). Very weak faults (impact peak ≲ 1.5x the healthy RMS) are still Normal:
  the z-score floor in the 3-6 kHz band is raised by the machine's own 4x line.

## Expected result on these cases
All 5 Normal windows → Normal (5/5), same as v1, with a large margin (max fault score 0.29 vs 3).
The field IR event should now be classified IR if its BPFI comb stands > 3 σ above the envelope
noise floor in any band; there is no recording to verify this.
