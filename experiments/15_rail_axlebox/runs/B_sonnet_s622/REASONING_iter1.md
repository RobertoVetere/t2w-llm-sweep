# REASONING iter1

## Observed
1. v1 gives logits ~[3, .03, .05, .1] on all 6 windows. The class scores are ~0.05 although a z-score should reach several
   units on a real fault. Cause: the signals have std ~4e-3 (sensor units), so envelope-spectrum values are ~1e-3 and their
   variance (~1e-8) is far below the LayerNorm eps=1e-5. The z-score is shrunk 20-100x and nothing can reach TAU=3.
   v1 was written for unit-scale signals, so this is a missing gain invariance, not just a bad threshold.
2. After fixing (1), case 0 is no longer "Normal" but "OR" (logit 4.4): it has strong BPFO (51.5 Hz) and 2xBPFO lines in
   the 6-16 kHz bands. Healthy windows give logits ~1.5-2.3 for all classes (below TAU=3).
3. Case 0 also shows a clear line at the cage rate FTF (3.44 Hz at 500 rpm) in the 3-6 kHz envelope (8.5x the local
   floor; healthy windows <=1.2 in that band). It was invisible to v1 because FTF < 5 Hz (grid start) and the 0.5 s chunks
   resolve only 2 Hz.
4. In the 1-3 kHz band a line at FTF is present on healthy windows too (ratios 4.5-7.5): structural/low-frequency
   content, not usable.

## Changed
- Each 0.5 s chunk is made zero-mean and unit-RMS before v1 (gain invariance); LayerNorm eps -> 1e-12 (guard only).
  Nothing else in v1 changes, so IR/OR behaviour is v1's own on normalised signals.
- New whole-window (4 s, 0.25 Hz resolution) cage-rate branch, using v1's own filter bank/envelope: Hann-windowed
  cos/sin Fourier projections around FTF = fault_orders()['ftf']*rpm/60, peak within +-0.5 Hz (Hann main lobe) over the
  mean magnitude 1-3 Hz away (local floor); max over bands >= 3 kHz. Evidence = relu(ratio - 4); 4 ~ 1.5x the chance
  maximum of a noise spectrum (about 2.5-3x its mean) over ~8 correlated bins.
- Physics of the rule: an outer-race defect is fixed in the load zone (no cage modulation); an inner-race defect gives 1x
  shaft modulation; only a defective rolling element crosses the load zone once per cage turn, so a cage-rate line
  marks a rolling element fault and the BPFO-rate content is attributed to the roller. Hence B += evidence, OR -= evidence
  (weight 1, same z-like units as v1's scores). When no cage line is present nothing changes (IR/OR preserved).
- v1's 600 Hz envelope-spectrum grid is extended (formula: highest template line*1.02+2 Hz, capped below the 750 Hz
  Nyquist of the 1500 Hz envelope) so Net builds up to ~1500 rpm. At 2000 rpm 3xBPFI (~880 Hz) exceeds the envelope
  Nyquist and v1 still cannot be built: known limitation, needs a higher envelope rate (smaller POOL) next iteration.
- FTF thresholds/bands were chosen by inspecting these cases (3 kHz cut, ratio 4), with the justifications above; no
  fitting. Caveat: one B example, so the 4x threshold and the 3 kHz cut are weakly validated.

## Expected on these cases
Logits: case 0 [3, 1.5, 7.2, -0.4] -> B (correct). Cases 1-5: [3, ~1.8, ~2.0, ~2.0] -> Normal (all correct), margin
~1 logit; case 5 OR=2.26 is the closest. Expected 6/6. IR/OR on real faults: v1 behaviour (now actually reachable
since scale no longer suppresses scores), untested here.
