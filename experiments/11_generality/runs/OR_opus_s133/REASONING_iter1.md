# REASONING iter1

## Observed
- v1 has no OR template; its OR logit is the constant -10, so OR can never win (window 0, 21 mil OR, -> Normal).
- Analysis of the envelope z-spectrum (`analyze.py`, using v1's own layers):
  - OR window (1750 rpm, fr=29.17 Hz, BPFO=104.6 Hz): clear line at BPFO, z=4.9 (band 1-3 kHz) and 4.6 (3-6 kHz).
    2xBPFO is weak (z=0.3 / 1.5), 3x-5x ~0. Shaft harmonics 1x/2x are also strong (z 5-6) and there is a line at
    BPFO-2x shaft (~46 Hz).
  - Healthy windows: BPFO and 2xBPFO z <= 0.6 in every band. Their largest lines are 4x shaft (~114-116 Hz, z up to
    5.3 in 3-6 kHz), which is 0.415x shaft (~12 Hz) away from BPFO, far outside the 2 Hz tolerance.

## Changed
- Added an OR template built from `fault_orders()`: BPFO (weight 1.0) + 2xBPFO (weight 0.5), weighted mean of z,
  same bin tolerance (1 % slip + 1 Hz resolution), same max over bands, same decision rule as IR/B (wins if > TAU=3).
- Physics: an outer-race defect is fixed in the load zone, so impacts at BPFO have near-constant amplitude ->
  no shaft-rate sidebands (unlike IR). Ball slip (1-2 %) makes the impulse train quasi-periodic, so harmonic k is
  smeared ~k times wider and loses peak height: the fundamental is the most reliable line, the 2nd gets half weight
  (v1's convention for secondary lines); 3x+ are not used because they lose coherence and would dilute the mean.
  2xBPFO (7.17x) does not coincide with BPFI, BSF, 2xBSF or 4xBSF. Requiring two lines (mean) rather than
  BPFO alone protects against a lone coincident peak such as the 4x-shaft line seen in healthy windows.
- IR and B templates, filter bank, envelope, Fourier and normalisation are unchanged; IR/B/Normal logits are
  bit-identical to v1 (checked on all 6 windows), so v1 behaviour on IR/B is preserved, except that a window
  can now be called OR if its BPFO score exceeds 3 and its IR/B scores.

## Expected on these cases
All 6 correct: window 0 -> OR (logit 3.57 vs Normal 3.00, from the 3-6 kHz band), windows 1-5 -> Normal
(OR logit 0.10-0.43). Margin on the OR case is modest (~0.4-0.6 z); a smaller OR fault with weaker BPFO could
still be missed, and a future iteration could weight bands or add an OR-specific check (e.g. BPFO - 2x shaft line).
