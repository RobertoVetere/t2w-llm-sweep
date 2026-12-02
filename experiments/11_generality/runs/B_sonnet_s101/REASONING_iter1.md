# REASONING iter1

## Observed
- v1 misses the B window (21 mils): logits N 3.00, IR 1.57, B 1.72, OR 2.83. Envelope spectra show no clean BSF/2xBSF line
  (z 1.5-2.4), only weak stuff at BPFI/1x. This fits physics: ball impacts are not strictly periodic (cage slip, rolling-sliding),
  so line-based detection of B is intrinsically weak.
- What is strongly different is impulsiveness: kurtosis of the 1-3 kHz band signal is 32.5 (healthy 2.9-3.6), 3-6 kHz is 8.1 (healthy 2.9-3.2);
  RMS is 4x healthy. Healthy windows are near-Gaussian (kurtosis ~3).

## Change
- Net wraps v1 unchanged (all fault orders still from t2w_base.fault_orders through HandNet).
- Added a kurtosis branch on the 1-3 and 3-6 kHz band signals (structural resonance bands where impacts ring), reusing v1's filter bank
  (signed 1x1 conv undoing the +h/-h rectifier pair). Evidence imp = ln(K/K0), K0 = 6 (2x the Gaussian value 3), gain 1 (per e-fold, no fit).
- B logit = max(v1 B, TAU + imp) when imp > 0, demoted by 5*(max(IR,OR score) - TAU)+ so that whenever a periodic race-fault line
  already crosses the v1 detection threshold, v1 behaviour (IR/OR) is preserved. IR, OR, Normal logits untouched.
  Rationale: impulsive but without clear race-defect periodicity -> ball.

## Expected
- B window: 4.69 vs Normal 3.00 -> correct. 5 healthy: kurtosis <= 3.64 < 6 so imp = 0, logits identical to v1 -> all Normal.
  Expect 6/6. Caveat: threshold K0 was picked by inspection (justified above) from one B case; IR/OR with high kurtosis but
  sub-threshold line scores could be called B (they were Normal in v1 anyway); not verifiable here.
