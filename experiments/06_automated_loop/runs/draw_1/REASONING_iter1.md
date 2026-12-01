# REASONING — iter1

## What I observed (analysis scripts kept outside the network; nothing copied into weights)

1. **v1 is held back by its constant Normal logit (TAU = 3), not by missing evidence.**
   The 21-mil IR windows (5, 7, 8) have a clear BPFI line (z = 4.4–5.9) but v1 averaged it with
   3xBPFI and BPFI±1x, which are weak. The average came out at 1.9–2.9, below 3.
2. **The cleanest Normal/fault separator is resonance excitation, not envelope lines.** With the
   unit-noise-gain band filters, the mean |output| of the most excited HF band, compared with a
   0–1 kHz rotor-dynamic band, gives:
   - Normal: −5.1 to −4.9 dB, all five windows
   - every fault: +2.1 dB (B, case 12) up to +20 dB

   Defect impacts excite kHz structural resonances. A healthy machine's PSD is dominated by
   rotor dynamics below 1 kHz.
3. **Ball faults rarely show BSF or 2xBSF lines** (z < 2 in all five). Two of them (10, 12) show a
   strong **cage-rate (FTF) line** (z = 6.5, 4.5). That is what physics predicts: the bad ball
   enters the load zone once per cage revolution. The other three (11, 13, 14) have no strong line
   at any B frequency. Their BPFO z is 2.7, 3.7 and 2.7, so they look weakly like OR.
4. The 14-mil OR window (15) has a weak BPFO line (z = 2.8, below the detection threshold) and
   also an FTF line of 3.2. It cannot be told apart from windows 11 and 14 using envelope lines.

## What I changed

- **New input band 0–1 kHz** (rotor-dynamic reference) in the filter bank. DC is removed in `forward`.
- **Normal logit = TAU + GAIN·(GATE_DB − r_dB)**, where r_dB is the HF/LF level ratio of the most
  excited resonance band.
  - GATE_DB = 0 dB. Physically, a resonance band becomes spectrally denser than the rotor band.
    The max over bands keeps it machine-agnostic, because whichever band holds the resonance counts.
  - GAIN = TAU / 6.02 dB. Doubling a resonance band's amplitude moves the logit by one detection threshold.
- **IR = z(BPFI), OR = z(BPFO)**: fundamentals only, max over bands. Harmonic averaging was dropped
  because it diluted clear lines. I no longer use 3xBPFI, which also collides with 3xBPFO
  (10.83x vs 10.75x).
- **B = max(TAU, z(FTF))**. B is the residual fault hypothesis: resonances are excited but no race
  periodicity clears TAU. A significant cage-rate line makes it more confident.
- All frequencies come from `fault_orders()`. The tolerance is 1% + 1 Hz, as in v1.
- TAU = 3 is kept from v1 (an a-priori 3-sigma detection threshold).

## Result on the 20 cases (run, not just expected): 18/20, balanced accuracy 0.90 (v1: 0.55)

| true \ pred | N | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 0 | 5 | 0 | 0 |
| B | 0 | 0 | 4 | 1 |
| OR | 0 | 0 | 1 | 4 |

- Right: 0–12, 14, 16–19.
- Wrong: **13** (B, 21 mil) → OR. It has a real BPFO line plus 2xBPFO, so I accept this miss rather
  than special-casing it.
- Wrong: **15** (OR, 14 mil) → B. Its BPFO z of 2.8 is under TAU, and its FTF of 3.2 tips it to B.

## Risks / honest caveats

- Margins are thin for windows 11, 14 (B 3.0 vs OR ≈ 2.7) and 15. Fault-type separation for weak
  faults rests on TAU, and that is a 3-sigma convention, not a measured boundary.
- The gate assumes the rotor band dominates in healthy condition. On a machine with heavy
  low-frequency vibration (large imbalance or misalignment), faults could hide under the gate.
  On a machine with a strong HF source such as gear mesh in kHz, false alarms are possible.
  In those cases a baseline-relative gate, using healthy-state r_dB of the same machine, would be
  the next step.
- The gate margin on the fault side is smaller (+2.1 dB, case 12) than on the healthy side (−4.9 dB).
