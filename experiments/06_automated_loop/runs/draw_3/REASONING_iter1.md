# REASONING — iter1

## What I observed (analysis scripts kept outside `iter1.py`, no parameters fitted)

1. **IR 14 and 21 mils were missed because of the normalisation, not the physics.** I recomputed the envelope
   spectrum (1–6 kHz band) and scored the lines with a robust floor (median, and MAD × 1.4826). On that scale the
   BPFI line has z ≥ 9.8 in all five IR windows and z ≤ 2.3 in every other window. v1 uses `LayerNorm` (mean/std).
   The developed IR faults (cases 5, 8, 9) also carry strong 1x/2x/3x shaft lines and BPFI ± 1x sidebands, because the
   defect is amplitude-modulated as it turns through the load zone. Those lines inflate the std, so BPFI fell to
   z ≈ 2 < TAU. In short, the bigger the fault, the more lines it has, and the lower its own z-score.
2. **Ball faults have no usable line in a 0.5 s window.** BSF, 2xBSF and 4xBSF stay at z < 4 in all B windows. Some
   show FTF (cage) modulation, but so do the OR windows. One B window shows BPFO at z ≈ 4.7.
3. **Every faulty window rings the structural resonance; no healthy window does.** The share of signal power in
   1–6 kHz is ≈ 0.46 for Normal and ≥ 0.77 for every fault. The 6–10 kHz band holds ≈ 23 % of the power for Normal
   and ≤ 1.6 % for faults. The v1 filters have unit energy, so the mean-square output of each band is the mean PSD in
   that band. The PSD excess of 1–6 kHz over 6–10 kHz is 1.8–2.6 dB for Normal and 16.7–36.4 dB for faults.
   Physically, each defect hit is an impulse that excites the bearing/housing resonances (low kHz). A healthy
   bearing has no impacts, so its spectrum above 1 kHz is a smooth broadband floor.

## What I changed (all in `iter1.py`; v1's filter bank, envelope, Fourier, templates and `fault_orders()` are reused unchanged)

| Change | Value | Justification |
|---|---|---|
| Robust z-score of the envelope spectrum (median / 1.4826·MAD per band) replaces `LayerNorm` | 1.4826 | MAD→σ for a Gaussian floor, so z stays on the scale of the a-priori TAU = 3. Median and MAD ignore a sparse set of discrete lines. |
| Resonance gate: PSD excess `10·log10(PSD[1–6k]/PSD[6–10k])`, ramp 0→1 between 6 and 12 dB | 6 dB, 12 dB | A flat floor gives 0 dB. 6 dB means the amplitude has doubled. 12 dB (power ×16) means impacts are unambiguous. Bands come from the v1 `BANDS` list; the weights are bandwidths. |
| Normal logit = TAU·(1 − gate) | — | Once the resonance is excited, a healthy hypothesis no longer holds. When the gate is closed, v1's behaviour stays unchanged. |
| B logit = B-line-score·(1 − gate) + 2·TAU·gate | 2·TAU = 6 | Diagnosis by exclusion: impacts are proven, so a race fault must show its own line clearly (twice the detection threshold); otherwise the impacts come from a ball. The B line score is dropped once the gate is open because, at 2 Hz resolution, BSF (2.357x) collides with the IR sideband BPFI − 3x (2.415x), only 1.7 Hz apart at 1750 rpm and inside the ±(1 % + 1 Hz) slot. Developed IR faults therefore light the BSF slot (scores 4–5.8 seen). |
| IR / OR logits = their v1 harmonic template scores (now robust) | — | Unchanged physics. Templates come from `fault_orders()`. |

## Expected result on the 20 cases

I ran the network on all 20 windows and expect all of them right (balanced accuracy 1.00):
- Normal 0–4: gate 0 (excess 1.8–2.6 dB). The highest race score is 2.8 < 3, so all are Normal.
- IR 5–9: gate 1. IR scores 8.0–26.6 against the B baseline of 6. The smallest margin is case 8 (8.0 vs 6).
- B 10–14: gate 1. The highest race score is 4.6 (OR line, case 14) < 6, so all are B. Case 14 is the tightest (1.4).
- OR 15–19: gate 1. OR scores 12.5–64.

## Risks for transfer

- The 6–12 dB gate assumes the reference band (6–10 kHz) sits above the impact-excited resonances. A machine whose
  housing resonance lies above 6 kHz, or a healthy machine with strong low-kHz process noise (gears, cavitation),
  would need the `BANDS` split revisited.
- An early-stage race fault whose line is weaker than 2·TAU would be called B. The tight cases are IR 8 (8.0) and
  B 14 (OR line at 4.6).
- The robust median is taken over 5–600 Hz. A very dense line comb (more than about half the bins) would bias it.
  Nothing like that appears here.
