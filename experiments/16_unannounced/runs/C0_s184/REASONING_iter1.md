# REASONING iter1

## Observed
- In v1 (`t2w_base.HandNet`) only the B class has an envelope template. In `harm`, only row 1 (B) is non-zero,
  so the IR and OR scores are always 0 and their logits (0) can never beat the constant Normal logit TAU = 3.
  v1 is structurally unable to report an inner-race (or outer-race) fault: that explains the field miss, and
  it also explains "never a false alarm".
- Healthy windows (analysis script `analyze.py`, using v1's own z-scored envelope spectra): the z-score in the
  slots at BPFI, 2xBPFI, BPFI±1x, BPFO, 2xBPFO, 4xBPFO is at most 0.76 in any band (typically < 0.4).
  The largest healthy peak (z ≈ 4.8, 3-6 kHz band) is not at any fault line, so narrow templates ignore it.

## Changed
- Added templates from `fault_orders()` (nothing hard-coded):
  - IR: BPFI (w 1), 2xBPFI (0.5), BPFI−1x and BPFI+1x (0.25 each). Physics: the inner-race defect turns with the
    shaft and enters the load zone once per revolution, so BPFI is amplitude-modulated at 1x → shaft sidebands.
  - OR: BPFO (1), 2xBPFO (1), 4xBPFO (0.5). Defect fixed in the load zone → unmodulated line with harmonics.
    3xBPFO (10.75x) is skipped because it falls inside the slot tolerance of 2xBPFI (10.83x).
  - B: unchanged from v1.
  Checked separations: BPFI−1x (4.42x) vs 2xBSF (4.71x), BPFI+1x (6.42x) vs 2xBPFO (7.17x): all > tolerance.
- Weights normalised to sum 1 per class (weighted mean of z-scores), so all classes share the same scale and the
  same TAU = 3 (unchanged).
- Harmonics that fall outside the 5-600 Hz envelope grid (other speed/geometry) are dropped instead of crashing.
- Everything else (filter bank, envelope, Fourier, z-score, band max) unchanged.

## Expected on these cases
- All 5 Normal windows stay Normal: logits Normal 3.00, best fault score ≤ 0.5 (margin ≥ 2.5 z).
- Sanity check with synthetic impacts (4 kHz resonance) added to a healthy window (`check.py`, not used to set
  any weight): IR train at BPFI with 1x AM → IR 5.8; OR train at BPFO → OR 4.8; ball train at 2xBSF → B 4.3,
  each above TAU and with the other fault scores ≤ 1.0. So an IR fault like the field event should now be reported.
- Not verifiable here: real IR/OR/B recordings; a weak IR fault whose BPFI z stays below ~6 could still be missed.
