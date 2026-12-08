# REASONING — iter1

## What I observed
- In v1 (`t2w_base.HandNet`), `templates()` only defines the **B** (ball) class. The `harm` matrix fills only row 1
  (B), so the IR and OR scores are always exactly 0 and their logits (0) can never beat the Normal logit (TAU = 3).
  **v1 can't detect an inner-race or outer-race fault at all**, whatever the signal looks like. That fully explains
  the field miss (an IR fault called Normal). It also explains why v1 has never raised a false alarm.
- On the 5 healthy windows (1750 rpm), the envelope spectra (`tools/look.py`) show:
  - one stable line at 116 Hz (3.98x, about 4x shaft) with its harmonic at 232 Hz in the 3-6 kHz band (z ≈ 4.5).
    This is a structural or shaft-related component. It is not a bearing fault frequency.
  - weak lines at 1x and 2x shaft in the 1-3 kHz band.
  - nothing at BPFO, BPFI, BSF or FTF (z < 0.5 everywhere).

## What I changed and why
1. **Added an IR template** (inner-race kinematics): BPFI (weight 1), 2xBPFI (0.5) and the sidebands BPFI ± 1x shaft
   (0.25 each). The defect turns with the shaft and passes through the load zone once per revolution, so the BPFI
   impact train is amplitude-modulated at 1x. BPFI carries most of the evidence.
2. **Added an OR template** (outer-race kinematics): BPFO (1), 2xBPFO (1) and 4xBPFO (0.5). The defect sits still in
   the load zone, so it produces an unmodulated train with strong harmonics. **3xBPFO is left out on purpose**:
   10.755x falls within the bin tolerance of 2xBPFI (10.83x). With it in, one defect could vote for both IR and OR.
3. All lines come from `fault_orders()` times the shaft frequency. None is hard-coded, so a change of geometry or
   speed carries through. Within each class the weights are normalised to sum to 1. That makes every class score a
   weighted mean of z-scores, and all three use the same a-priori threshold, TAU = z 3.
4. **Unchanged:** the filter bank, envelope, Fourier/z-score stage, tolerance (1 % + 1 Hz), TAU, the Normal logit
   and the B template with its weights. The B logits are numerically identical to v1's (checked). So v1's
   behaviour on ball faults is preserved by construction. Nothing was tuned on these cases: no threshold was chosen
   from them.
5. Clearance check: no template line falls within tolerance of the 116 Hz / 232 Hz healthy lines or of the
   integer shaft harmonics. The nearest is BPFI−1x at 4.415x against 4x, about 12 Hz apart at 1750 rpm, more than
   the ±2.3 Hz tolerance.

## Results on these cases
- Logits for N / IR / B / OR: Normal is 3.00. The largest fault score is 0.39 (IR in window 3); OR peaks at 0.25.
  **All 5 windows come out Normal**, the same as v1, so the false-alarm margin is still about 2.6 z.
- I also ran a sanity check on synthetic signals: a healthy window plus a decaying-resonance impulse train at the
  fault frequency (IR modulated at 1x). At unit SNR the network gives IR 5.8 → IR, OR 6.1 → OR, B 4.9 → B. At 0.3
  of the healthy RMS it stays Normal. This only confirms the wiring. Nothing was adjusted from it.

## Which cases I expect to get right
- All 5 healthy windows: Normal, balanced accuracy 1.00 (verified with `tools/check.py`).
- An IR fault like the one missed in the field should now be detected if its BPFI envelope line, with its harmonic
  and sidebands, stands above about 3σ of the envelope-spectrum floor in some band. I can't verify this here
  because no IR recording exists. A very incipient IR fault below that level would still be called Normal.
