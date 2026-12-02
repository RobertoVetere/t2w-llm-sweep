# REASONING iter1

## Observed
- v1 fails the ball window because its envelope-line evidence (BSF/2xBSF/4xBSF) is absent: envelope z at BSF multiples is <=2.3 (noise level), while BPFO sits at z~3.7 in 1-3 kHz, giving OR 3.01 vs Normal 3.00.
- The ball window is NOT impulsive-periodic but has a huge spectral change: power density in 1-3 kHz and 3-6 kHz is ~25x / 5x the healthy windows, while 6-10 kHz is ~6x lower. Max/min density across the 1-10 kHz bands is ~190x (2.3 decades) vs ~2x (0.3 decades) in the 5 healthy windows. RMS is 2.2x higher too (not used: absolute level is machine-dependent).
- Physical reading: ball strikes are irregular (slip), so no clean line spectrum, but each strike rings a structural resonance, concentrating energy in a narrow region.

## Change
`Net` subclasses v1 `HandNet` (all fault orders still come from `t2w_base.fault_orders()` via HandNet; IR/OR/B envelope paths untouched). Added a resonance-concentration feature: log10(max/min of power density) over the filter-bank bands below 10 kHz (reusing the v1 band filters; density = mean|band|^2 / bandwidth). Ball logit gets bonus = TAU*relu(conc - 1.0 decade) (1 decade = 10x power spread, far beyond healthy broadband noise), minus 2*relu(max(IR,OR score) - TAU): clear periodic race lines veto the bonus because they explain the ringing, which keeps v1 IR/OR behaviour (no bonus when race scores are well above threshold). Two constants (C0=1 decade, VETO=2) chosen by inspection with the stated justification; healthy windows have conc ~0.3 so the bonus is exactly 0 for them.

## Expected on these cases
- Window 0 (ball): B 5.36 vs OR 3.01, N 3.00 -> correct.
- Windows 1-5 (healthy): unchanged from v1 (bonus 0) -> correct. 6/6.
## Caveats
- Single ball example: C0 is a guess in the gap 0.3 .. 2.3, not validated. A healthy machine with a strong structural resonance, or a weak race fault with large resonance but race score slightly above TAU, may be misread as ball; IR/OR with weak envelope lines (<TAU) could also be called B. No IR/OR data to check.
