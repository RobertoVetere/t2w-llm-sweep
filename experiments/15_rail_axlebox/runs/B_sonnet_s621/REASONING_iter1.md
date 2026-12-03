# iter1 reasoning

## Observed
- v1 logits on all 6 cases were [3.00, 0.0x, 0.0x, 0.1x]: the fault logits are ~0.02-0.15 whatever the signal. Cause: the
  parameter-free LayerNorm (z-score of the envelope spectrum) has eps=1e-5, larger than the variance of the spectrum
  (~1e-6), so every z-score was shrunk ~100x and the threshold TAU=3 could never be reached. v1 could not detect any fault
  (including IR/OR) at this signal level.
- Case 0 (roller fault, 500 rpm): envelope spectrum has FTF (3.5 Hz, 12x median, bands 1-6 kHz) and 2FTF, plus BPFO (51.25 Hz)
  and 2xBPFO in the 6-10 kHz band (12x, 9x), no BPFO+-FTF sidebands, and little at BSF/2BSF/4BSF (2-4x). So the
  roller-spin templates of v1 are weak evidence; the cage frequency is the strong, physical signature
  (a defective roller is carried round by the cage and is seen by the load-zone sensor once per cage turn).
- v1 also (a) processed 0.5 s chunks (2 Hz resolution; grid starts at 5 Hz so FTF=3.4 Hz at 500 rpm, 1.4 Hz at 200 rpm
  was not even on the grid), (b) had a fixed 5-600 Hz grid, so for rpm ~2000 the 3xBPFI template falls off the grid (crash).

## Changes
1. z-score fixed: envelope divided by its mean (modulation depth, level independent) and LayerNorm eps=1e-12.
2. Whole 4 s window analysed in one pass (0.25 Hz resolution); Hann + 8 phases as in v1.
3. Frequency grid scales with rpm: starts at 0.7*FTF, goes to 1.05*(highest template)+3 Hz, step 0.5 Hz (x fr/8 above 500 rpm to keep
   matrix size constant); envelope decimation factor chosen (power of 2, <=32) so rate >= 2.5*fmax. Works 200-2000 rpm.
4. New "cage" template FTF, 2FTF, 3FTF(0.5) from fault_orders()['ftf']. B logit = max(roller-spin score, cage score).
5. OR logit = OR score - cage score. Physical: BPFO = NB*FTF; a stationary outer-race defect is not modulated at the
   cage rate, whereas BPFO energy accompanied by cage-rate modulation is the footprint of a rolling element passing the
   outer race. Pure OR (no FTF) and IR (not touched, same template as v1) are unchanged in logic.
6. TAU 3.0 -> 3.5: with the z-score working, the null (max over 5 bands and slot bins) has mean ~2, healthy cases peak 2.4;
   3.5 sits above this and well below real lines (5-13).

## Results (run.py)
case 0: [3.5, 0.99, 5.93, 2.53] -> B (correct). Cases 1-5 (healthy): max fault logit 2.41 < 3.5 -> Normal, all correct
(6/6 expected). Margin on healthy case 5 / 4 is ~1.1 only. Synthetic impulse trains (not in weights, only checked
afterwards) at 200/500/1000/2000 rpm: IR, OR detected as IR, OR; roller-modulated trains as B; no-fault noise Normal.
Unverified: real IR/OR with FTF sidebands (IR normally shows 1x sidebands, not FTF) -- the OR-minus-cage rule could
suppress a real OR if the cage line is also elevated by noise (z~2 only subtracts ~2).
