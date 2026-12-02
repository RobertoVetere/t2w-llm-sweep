# REASONING iter1

## Observed
- v1 has no IR detector (logit const -10). The IR window (14 mil, 1750 rpm) has kurtosis 21 vs ~2.9 healthy.
- v1's z-score at BPFI is 3.5 in two bands only: barely above TAU=3, and unreliable. Cause: LayerNorm eps (1e-5)
  dominates the tiny envelope amplitudes in high bands, so z-scores there are crushed (median envelope-spectrum
  amplitude drops from 8e-4 at 1-6 kHz to 3e-5 at 10-22 kHz).
- A scale-free statistic, peak/median of the envelope spectrum at BPFI (x shaft speed), is 7.5-15 in all 5 bands for the
  IR window, versus <=2.6 for all healthy windows in all bands. 2xBPFI: IR 3-7, healthy <=3.2.

## Changed
- `Net` = v1 `HandNet` (kept intact, same weights, same path for Normal/B/OR) + IR branch on the same envelope spectrum:
  gather bins at BPFI and 2xBPFI (from `fault_orders()`, tolerance 1%+1 Hz as in v1), max over the bins,
  divide by spectrum median, weighted mean (1.0, 0.5), max over bands.
- IR logit = TAU + 0.5*(score - 5). Threshold 5 = ~2x the healthy noise peak/median (~2-3); slope 0.5 a priori.
  Nothing fitted; thresholds chosen from a physical argument (noise-floor ratio), no search.
- B/OR logits and Normal constant untouched, so B/OR behaviour is exactly v1's, except that IR could now win on a B/OR
  window only if it had a line at BPFI/2BPFI (orders 5.415/10.83, well separated from BPFO 3.585, 2BSF 4.713).

## Expected
Logits: IR window 3.0/6.44/1.15/0.38 -> IR. Healthy windows IR logit 1.5-1.8 < 3 -> Normal. Expect 6/6 correct.
Risk: margin on IR is moderate; the 2x harmonic weight dilutes the score, healthy margin is large (score ~2.5 vs 5).
