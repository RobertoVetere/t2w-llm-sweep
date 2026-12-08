# REASONING — iter1

## What I observed
- In v1 (`t2w_base.HandNet`) only the B template exists (`templates()` returns only "B"; the
  `harm` matrix has rows IR and OR all zero). The IR and OR logits are therefore always 0 and can
  never beat the constant Normal logit TAU = 3. The field miss (inner-race fault classified Normal)
  is structural: v1 could not output IR (or OR) for any signal. Its "no false alarms" record is
  partly a consequence of this.
- Healthy windows (`_probe.py`): z-scores of the envelope spectrum at BPFI, BPFI±1x, 3xBPFI, BPFO,
  2xBPFO, 4xBPFO are all ≤ 0.5 in every band. The strongest healthy line is the 4x shaft line in the
  3-6 kHz band (z 2.8-5.6), plus 1x/2x shaft in 1-3 kHz (z ≈ 1.3). None of these coincide with fault lines.

## What I changed (`iter1.py`, class `Net(rpm)`)
Pipeline identical to v1; only the templates are new. All orders come from `t2w_base.fault_orders()`.
- **IR**: BPFI (w 1), BPFI−1x and BPFI+1x (w 0.25 each). The inner-race defect turns with the shaft and
  crosses the load zone once per revolution → 1x amplitude modulation → sidebands of amplitude m/2;
  m ≈ 0.5 gives 0.25. 2xBPFI (10.83x) is deliberately excluded: it lies ~0.075x (~2 Hz) from 3xBPFO
  (10.755x), inside the ±(1 % + 1 Hz) gathering window, so it would let OR faults raise the IR score.
- **OR**: BPFO (w 1), 2xBPFO (w 0.5), 4xBPFO (w 0.25). Fixed defect, always loaded → no 1x
  modulation; envelope harmonics decay with order. 3xBPFO skipped (same collision).
- **B**: unchanged from v1.
- Weights normalised by their sum (score = weighted mean of z) so the same a-priori threshold
  TAU = 3 (3-sigma line) serves every class; Normal stays the constant TAU, as in v1.
- Separation checked by reasoning: nearest cross-class / healthy-line gaps are ≥ 0.3x (≈ 9 Hz at
  29 Hz shaft), larger than tolerance (~2.3 Hz) + Hann main lobe (~4 Hz). Caveat for portability:
  at much lower speeds (< ~1000 rpm) BPFO and BPFI−1x approach the 4x shaft line in Hz; the grid
  resolution (1 Hz, ~2 Hz true resolution) would then be the limit.

## Expected result on these cases
All 5 healthy windows → Normal. Measured: logits Normal 3.00; IR 0.09-0.39, B 0.10-0.31,
OR 0.07-0.21 (margin > 2.6 to the threshold). B behaviour is identical to v1.
Sanity only (not used to choose anything): a weak synthetic impact train (0.5 × healthy RMS,
4 kHz resonance) added to a healthy window gives OR 3.48 (detected); IR 2.95 and B 2.83 just
below 3 at that tiny amplitude, i.e. each class responds to its own frequency and not the others.
