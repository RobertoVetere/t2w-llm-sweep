# REASONING iter1

## What I observed
- In v1 only the B (ball) template existed. The IR and OR rows of the harmonic layer were zero, so the IR and OR logits were always 0. **v1 could never report an inner-race fault**, whatever the signal. This was a structural cause, not a threshold problem.
- Envelope spectra of the IR window (21 mils, 1730 rpm; analysis script `ana.py`):
  - BPFI (156 Hz): z = 5.1 in the 3-6 kHz band and 3.3 in the 1-3 kHz band. 2xBPFI: z = 3.7 in 1-3 kHz.
  - The 1x shaft line in the envelope is strong (z 4.6 and 5.2). Healthy windows have z ≤ 1.3 there. This is the load-zone modulation of a rotating defect.
  - Spurious lines that come from IR and would mislead naive templates:
    - "BSF" (68 Hz) z ≈ 4 is really BPFI − 3x shaft (69.5 Hz).
    - "3xBPFO" (310 Hz) z = 3.7 is really 2xBPFI (312 Hz). This is because BPFI + BPFO = Nb, so 3xBPFO ≈ 2xBPFI to within 1 %.
- Healthy windows: every fault-related line has z < 1. The only strong line is about 4x shaft speed (114-116 Hz, z up to 4.8 in 3-6 kHz). It is a machine line, more than 10 % away from every fault line used.

## What I changed (`iter1.py`, class `Net(rpm)`)
1. **IR template**. Its frequencies come from `fault_orders()` and shaft speed.
   - Slot 1: BPFI merged with its ±1x sidebands (max over the three). Weight 1.0.
   - Slot 2: 2xBPFI merged with its ±1x sidebands. Weight 0.5.
   - Slot 3: the 1x shaft line. Weight 0.5.

   Why: a rotating inner-race defect passes through the load zone once per revolution. That modulates the BPFI impacts at 1x, which spreads energy into sidebands and puts a 1x line in the envelope. Harmonics decay, so they get half weight. The 1x line is non-specific, so it is only supporting evidence. On its own it contributes at most a quarter of its z, so it can never trigger an alarm alone.
2. **OR template**: BPFO (weight 1.0) and 2xBPFO (weight 0.5).
   - No sidebands, because the defect is stationary.
   - 3xBPFO is deliberately left out, because it coincides with 2xBPFI.
3. **Generalised slots**: a slot can be the union of several frequency windows, and the slot value is their max. The tolerance per line is the same as v1: 1 % + 1 Hz. A line that falls above the 600 Hz grid is dropped and the weights are renormalised. Per class, the weights are normalised to sum to 1, so every score is on the z scale of TAU.
4. **Kept unchanged**:
   - the front end;
   - the B template (so the B logits are bit-for-bit those of v1);
   - TAU = 3 for Normal;
   - the head.

   This preserves v1's behaviour on ball faults and its false-alarm margin.
   - Possible leakage between classes: 2xBPFO can catch a 3xBSF line from a ball fault, but only at a third of the OR weight.
   - The IR sidebands stay at least 6 % away from the BSF harmonics that B uses.

## Expected result on these cases
All 6 correct (I checked by running the network with `run1.py`):
- IR window: IR logit 4.07 against Normal 3.00 (B 1.02, OR 0.43).
- Healthy windows: the highest fault logit is 0.64, against Normal 3.00.

## Risks
- The IR margin is moderate (about 1 z). An IR fault whose BPFI line is weaker than this one would still be missed.
- OR detection is untested here, because there are no OR examples. It is reasoned only from kinematics.
