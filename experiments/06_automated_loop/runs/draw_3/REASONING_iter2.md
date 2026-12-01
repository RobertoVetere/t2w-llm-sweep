# REASONING — iter2

## Starting point
iter1 classifies all 20 cases correctly (balanced accuracy 1.00). I looked for the weakest decision left in it,
not for another class to fix. Analysis scripts are in `analysis/` (`a2.py`, `a3.py`, `tail.py`, `run2.py`). They are
not imported by `iter2.py`.

## What I observed
1. **The tightest margin in iter1 is a near false alarm, not a fault.** Healthy window 1 has an OR line score of 2.80
   against the Normal threshold TAU = 3 (margin 0.20). Every other decision has a margin of at least 1.4.
   A false alarm is exactly the property v1 was praised for not having.
2. **Why it is that close.** TAU = 3 is a single-bin threshold, but the network does not test one bin. Each class score
   is built from slot maxima: 9 slots of 3–12 grid bins, in each of 5 bands. With an envelope record of
   T = L/FENV ≈ 0.49 s, there is one independent Fourier value per 1/T ≈ 2 Hz, so a window gets about 124–136
   independent looks (depending on rpm). The fault slot itself is a noise bin on a healthy machine. Under a Rayleigh
   floor, the robust z of a single bin exceeds 3 with probability 6.5e-3. Over about 130 looks, a z>3 somewhere is
   expected in most healthy windows. The scores stay below 3 only because each class score averages several slot
   maxima.
3. **Ball faults: no new positive evidence.** The top envelope lines of the B windows are FTF (cage, 0.38–0.42x) in
   cases 10 and 13 only. Cases 11, 12 and 14 have no line above z ≈ 6.6 and a kurtosis ≈ 3 (no impulsiveness). OR
   windows also show FTF lines, so an FTF bonus for B would not be exclusive. I did not add one. "B by exclusion
   after the resonance gate" (iter1) stays the only mechanism.
4. Healthy windows carry strong machine lines at about 3.95x and 7.9x shaft (z up to 35). They fall outside every
   fault slot, so they do no harm, but they show that the healthy envelope spectrum is not pure noise (see risks).

## What I changed (one change)
| Change | Value | Justification |
|---|---|---|
| Normal threshold while the gate is closed: `TAU` → `Z_DET`, computed in the constructor | ≈ 5.5 at 1730–1797 rpm | Away from lines, each envelope-spectrum bin is a Fourier coefficient of a long noisy record. It is therefore circular complex Gaussian (CLT), and its magnitude is Rayleigh. `Z_DET` is the robust z (median, 1.4826·MAD of a Rayleigh) of the Rayleigh quantile with per-look probability p = 1 − (1 − PFA)^(1/N). |
| PFA (per window, any fault alarm on a healthy machine) | 1e-3 | A usual monitoring requirement (a few alarms per hour of 0.5 s windows before any confirmation logic). Chosen a priori. |
| N (independent looks) | counted from the actual slot layout: distinct bins per slot × (1 Hz grid · T) per slot, × 5 bands | The slots come from `templates()`/`fault_orders()` and rpm, so N and `Z_DET` follow the geometry and speed of any new machine. It is a union bound: a weighted mean of slot maxima can exceed z only if some bin does, so the bound is conservative. |
| Assertion `Z_DET ≤ B_BASELINE (2·TAU)` | — | The ball-by-exclusion baseline must stay above the detection threshold. Otherwise a race line too weak to be detected on a quiet machine could beat the ball hypothesis on an excited one. |

Everything else is iter1 unchanged: robust median/MAD z-score, 1–6 kHz vs 6–10 kHz resonance gate (6→12 dB),
B baseline 2·TAU once the gate is open, and IR/OR scores from the v1 templates. All frequencies come from
`fault_orders()`.

## Expected result on the 20 cases (run, not fitted)
All 20 correct, balanced accuracy 1.00. Only the Normal logit changes, and only while the gate is closed:
- Normal 0–4: Normal logit 5.51–5.52 against the highest race/ball score of 2.80. The margin grows from 0.20 to 2.7.
- IR 5–9, B 10–14, OR 15–19: gate fully open (excess ≥ 16.7 dB), so the logits are identical to iter1.
  The tightest cases are still B 14 (OR 4.62 vs 6) and IR 8 (8.02 vs 6).

## Risks / honest caveats
- **The Rayleigh model is optimistic about the tail.** On the healthy windows, bins inside fault slots exceed z = 3
  in 2.4 % of cases (Rayleigh predicts 0.65 %). The largest of 1270 slot bins is z = 4.5, still below `Z_DET` = 5.5.
  Likely causes are a coloured (sloping) envelope floor that a single global median does not follow, and leakage
  from machine lines. The real false-alarm rate is therefore higher than 1e-3, but it is still well below that of
  TAU = 3. A local (running) median floor would be the next physical refinement. I did not make it here because
  it does not change any decision on these cases.
- **Cost of the higher threshold.** A race fault that has not yet excited the resonance (gate closed) needs a line
  score > 5.5 instead of > 3 to be reported. That is the intended trade-off (no false alarms). Faults that excite
  the resonance, which is all 15 faulty cases here, are not affected.
- iter1's transfer risks still apply: the 1–6 / 6–10 kHz split of the gate, and machine lines that happen to fall
  inside a fault slot on another machine.
