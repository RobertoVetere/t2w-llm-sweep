# REASONING — iter1

## What I observed (report_v1.md + my own analysis scripts in `_analysis/`)

1. **Detection is v1's bottleneck, not classification.** v1's Normal logit is the constant TAU=3. Healthy windows
   score at most ~0.6. But 10 of the 15 faulty windows score between 1.2 and 2.4 for the right class, so they fall
   under 3 and are called Normal. Envelope periodicity alone cannot tell small or "quiet" defects from health.
2. **Energy separates healthy from faulty cleanly.** RMS acceleration in 1–6 kHz (the band where impacts excite
   housing and sensor resonances) is ~0.04 g in all 5 healthy windows and ≥0.14 g in all 15 faulty ones, a ~3.3x
   gap. Overall kurtosis does **not** separate them: cases 14, 16 and 17 have kurtosis ~3.
3. **The ball lines are shifted by cage slip.** Envelope peaks in ball-fault windows sit at 0.38x (FTF = 0.398x),
   2.26–2.29x (BSF = 2.357x) and 4.53x (2xBSF), which is 4–5 % below the no-slip kinematics. The OR windows also show
   BPFO−4 %. v1's ±1 % windows missed all of these. Ball faults also show the FTF (cage) line strongly
   (z = 3.3–6.4 in cases 11–13). v1's B template did not use FTF.
4. **There is a geometric coincidence.** BSF (2.357x) lies within resolution of the inner-race sideband BPFI−3x
   (2.415x). That is why IR windows 5, 7 and 9 show a "BSF" peak with z≈4.8. With wider slip windows, 2xBSF also
   reaches BPFI−1x.

## What I changed (`iter1.py`, class `Net(rpm)`)

- **Slip-aware line windows, derived from kinematics.** Cage slip s ∈ [0, SLIP=5 %] lowers FTF, BSF and BPFO (and
  their harmonics) and raises BPFI by Nb·FTF·s. The ±1x sidebands move with the carrier. Nb comes from
  `bpfo/ftf`, so every frequency still comes from `fault_orders()`. On top of the slip range, each window adds ±1 %
  for speed error and ±1 Hz for grid resolution.
- **Ball template rebuilt from ball-fault physics:** 2xBSF (weight 1, the defect hits both races each spin
  revolution), BSF (0.5, the two impacts are unequal) and FTF (1, the cage carries the ball through the load zone).
- **Explaining away:** a ball line whose window overlaps a BPFI−k·1x sideband (k=1..3, found in the constructor,
  so it adapts to any geometry) counts only for `relu(z_line − z_BPFI)`. The argument is that in an inner-race comb
  the sidebands are not stronger than the carrier. This is one Linear layer followed by a ReLU.
- **Second, independent detector (energy):** band-pass 1–6 kHz with unit passband gain, then RMS, then
  `octaves = log2(rms / A_alarm)`. The Normal logit is `TAU − KAPPA·octaves`, with KAPPA = TAU, so one octave
  (6 dB) above the alarm level is as strong as an envelope line at z = TAU. A_alarm = 0.08 g at 1750 rpm, scaled
  linearly with rpm. I chose this level by inspection as the geometric middle between healthy rolling noise and
  impacting (~0.9 octave from each group). **Caveat for transfer:** an absolute g level depends on the sensor mount
  and the machine. On a new machine it should be set to ~2x that machine's healthy baseline.
- Unchanged: filter bank, envelope, Fourier/z-score front-end, IR and OR templates (IR: BPFI, BPFI±1x; OR: BPFO,
  2xBPFO), and the max over bands.

## Result on the 20 cases (I ran it): balanced accuracy 0.85 (v1: 0.50)

| true \ pred | N | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 0 | 5 | 0 | 0 |
| B | 0 | 0 | 3 | 2 |
| OR | 0 | 1 | 0 | 4 |

- **Expected right (17):** 0–4 (Normal, Normal logit ~5.7 against fault scores ≤0.6, so the margin is large),
  5–9 (IR), 11, 12, 13 (B), 15, 17, 18, 19 (OR).
  - Case 17 is fragile: OR 1.75 against B 1.30.
- **Expected wrong (3):**
  - **10 (B 21 mil) → OR.** It has a strong 3.43x peak that falls inside the slipped BPFO window, and its BSF peak
    is partly explained away by a weak BPFI.
  - **14 (B 7 mil) → OR.** It is detected by energy but has no usable ball line.
  - **16 (OR 14 mil) → IR.** It is detected by energy but has no line above z≈2 at BPFO.
  - Windows 14, 16 and 17 look almost identical: about 0.14 g, kurtosis about 3, and only weak envelope lines. With
    only the envelope spectrum available, they cannot be resolved reliably.
- **No false alarms.** Every faulty window is detected (0 called Normal).

## Ideas for the next iteration

- Use the fact that impacts are spread over the bands differently for each class.
- Use cyclostationary measures (spectral correlation at FTF), which separate ball faults better than the plain
  envelope.
- Make the energy alarm relative (for example, a ratio of resonance band to a non-resonant band) so it transfers
  better between machines.
