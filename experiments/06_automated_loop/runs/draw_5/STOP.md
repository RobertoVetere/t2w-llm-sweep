# STOP after iteration 1 (draw 5)

I did not write `iter2.py`. I found no further change that has a physical explanation and also fixes
any of the three remaining errors of `iter1` (balanced accuracy 0.85: cases 10, 14 and 16 are wrong).
The changes I tested either leave the confusion matrix unchanged or make it worse. Adding them would add
complexity without adding knowledge. Scripts are in `_analysis/` (`peaks.py`, `probe.py`, `proto*.py`).

## What I observed

1. **Cases 14 (B, 7 mil), 16 (OR, 14 mil) and 17 (OR, 14 mil) are physically the same signal.**
   - Band RMS in ten bands from 0 to 24 kHz agrees to within about 0.01 g in every band:
     0.107/0.117/0.112 g at 2–3 kHz and 0.088/0.084/0.083 g at 3–4 kHz.
   - Kurtosis is about 3 in every band, so the signals are not impulsive.
   - The envelope spectra have no line at any fault frequency above z ≈ 3 in any band. The only strong lines
     are 1x, 2x and 4x shaft in the 6–10 kHz band, and those appear in all three windows.
   - Without impacts, there is nothing that can tell a ball defect from an outer-race defect. `iter1` calls 17
     correct only because of a z = 2.8 line at 3.39x, which is 5.3 % below BPFO. That is noise inside a wide
     window, not real evidence. No physical rule separates 14 from 16 and 17. Any rule that "fixed" them would
     be a choice made by looking at the labels.
2. **Case 10 (B, 21 mil) contains a genuine ball-pass-at-outer-race line.**
   - Its ball signature is clear: BSF at 2.289x (−2.9 %), 2xBSF at about 4.55x, and the cage line near 0.36–0.38x.
   - It also has a line at 3.434x. That equals Nb × the observed cage frequency (9 × 0.3815). In other words,
     it is BPFO at the same cage slip.
   - A rolling-element set passing a stationary race produces this line through varying compliance whatever
     the defect is. With 4 % cage slip, it falls inside any honest BPFO window. The same line shows up in case
     13 (3.394x = 9 × 0.377x), which is correctly called B.
   - Only its strength could separate "OR defect" from "compliance BPFO". Its z ≈ 4.5 is in the same range as
     genuine weak OR windows (16 and 17 are weaker still). So no amplitude threshold separates them without
     breaking other cases.

## What I tried (all physically motivated, none adopted)

| Change | Physical argument | Effect on the 20 cases |
|---|---|---|
| One shared slip/speed hypothesis for all harmonics of a class (max over hypotheses instead of an independent max per line) | All harmonics of one defect move by the same factor | Same confusion matrix (0.85). False OR scores in the IR windows drop by about 1. |
| Cage slip ≤ 2 % for BPFO/BPFI, ball-spin deviation ≤ 5 % for BSF | Literature: race frequencies slip 1–2 %, ball spin deviates more | 0.85. Case 10 is still OR, through the +1 % speed tolerance. It is contradicted by case 10, whose cage really slips about 4 %. |
| ±FTF sidebands around 2xBSF in the ball template | The cage carries the ball through the load zone, which gives amplitude modulation at FTF | 0.85. The B margins get smaller. |
| Count only the part of each line above a noise offset Z0 (0.5–2) | A line at noise level is not evidence | 0.80–0.85. Cases 16 and 17 fall back to Normal. Case 10 stays OR. |
| Explaining away only by a significant BPFI carrier | Sidebands need a detected carrier | No change in the predictions. |

## Expected result if `iter1` is kept

- 17 of 20 correct: 0–4, 5–9, 11, 12, 13, 15, 17, 18 and 19.
  - Case 17 is correct by chance, as explained above.
- 3 wrong: 10 (→ OR), 14 (→ OR) and 16 (→ IR). They are explained above.
- Balanced accuracy 0.85, with no false alarms and no missed detections.

## What would move things further (needs more information, not more reasoning)

- **A longer record** (more than 0.5 s). This would give finer resolution, so that BSF, its FTF sidebands
  and slipped BPFO could be told apart. It would also let a cyclostationary measure average enough cycles
  for weak ball faults.
- **A measured shaft speed or a tachometer.** The ±1 % speed tolerance is what lets case 10's 3.43x line
  into the OR window.
- **The healthy baseline of each machine.** This would replace the absolute 0.08 g energy alarm of `iter1`.
