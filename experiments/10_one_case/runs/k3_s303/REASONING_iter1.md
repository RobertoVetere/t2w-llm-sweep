# REASONING iter1

## What I observed (analysis scripts in `analysis/`)
- Envelope spectra (same bands/tolerances as v1): the ball windows have **no reliable line** at BSF / 2xBSF.
  The 7-mil windows (#0, #1) have their biggest fault-order z at BPFO (~4 in 1-3 kHz) and z~2 at BSF;
  the 21-mil window (#2) shows FTF/BSF at z~4.5, but healthy windows also reach z~3.5-4.5 at random
  orders (FTF, BPFO, BPFI) in the 16-22 kHz band. Envelope-order evidence alone cannot separate them.
- Kurtosis: 7-mil ball windows are Gaussian (~3.1), only the 21-mil one is impulsive (12.9). Not usable for small faults.
- **Spectral energy distribution is the clear signature**:
  - healthy: ~34% of energy below 1 kHz, the rest spread over 4-5 kHz and 8-10 kHz; HF/LF amplitude ratio R = 2.9-3.7 dB.
  - ball fault: 85-93% of energy in 2-4 kHz (an excited housing/bearing resonance), <6% below 1 kHz; R = 12.5-19 dB.
  - The rotor-dynamic level is unchanged: velocity RMS 10-1000 Hz is 0.15-0.17 mm/s in all 8 windows.
    So the fault adds HF impact energy on top of an unchanged machine; it does not change the rotor.

## What I changed
`iter1.py` keeps v1 intact (`HandNet` inside) and adds a gate:
- `R = 20 log10(mean|x_HF| / mean|x_LF|)` with a complementary FIR split at 1 kHz (ISO 10816 running-vibration band
  below, impact-excited resonances above). Dimensionless, independent of speed, geometry, and sensor gain.
- `A = relu(R - 7 dB)` (1 logit per dB, same scale as v1 z-scores). 7 dB = HF amplitude more than 2.2x the rotor
  vibration (5x in power), which rotor dynamics cannot produce in the kHz range. Chosen by inspection between
  healthy (~3 dB) and faulty (>12 dB); about 4-5 dB margin on each side.
- Logits: Normal = TAU; IR = s_IR + A; OR = s_OR + A; B = max(s_B, TAU - 0.1) + A.
  The physical logic: excess bearing excitation means there is a fault. It is IR/OR only if v1's envelope test finds that
  class's periodic signature (at its own 3-sigma level). Otherwise it is B, because ball faults by physics have the
  least periodic impact train (ball spin axis wanders, cage modulation).

## Preservation of IR/OR behaviour (by reasoning, no examples)
- A = 0 gives exactly v1's argmax on any window.
- Any window v1 called IR/OR/B (score > TAU, highest) keeps its label: all fault logits shift by the same A, and the
  B floor (2.9) is below any winning v1 score.
- New risk: an IR/OR fault that v1 **missed** (score < 2.9) but that has high HF energy is now labelled B instead of
  Normal (still wrong, but now it raises an alarm). Second risk: on a machine whose healthy HF/LF ratio is naturally
  above 7 dB (very smooth rotor, or a loud high-frequency source such as a gearbox), the gate would raise false alarms.
  R0 may need checking on such machines.

## Expected result on these cases
All 8 correct (checked by running the network): B windows R = 12.8 / 12.5 / 19.0 dB, which gives B logits of 8.7 / 8.4 / 14.9
vs OR 7.9 / 8.0 / 13.4 and Normal 3. Healthy windows R = 2.9-3.7 dB, so A = 0 and the output is v1's Normal.
The tightest margin is B vs OR on #1 (0.4), set by v1's sub-threshold OR score of 2.5.
