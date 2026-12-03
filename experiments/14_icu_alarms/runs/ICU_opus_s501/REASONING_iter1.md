# REASONING — iteration 1

## What I observed (case 0, false alarm called VT by v1, logits [-0.30, 0.30])

- ECG: about 9.6–4.0 s before the alarm onset (t = 10.4–12.0 s of the 16-s record) both leads show a short run of
  about 6 wide, fast complexes (~210/min). The rest of the record is a slow (~60–80/min), somewhat irregular,
  narrow-QRS rhythm, with motion-like slow waves in lead 0.
- ABP and PPG: no ejection during the run (smooth diastolic decay, one small beat). From 3.1 s before onset to the
  onset there are 3–4 normal, strong arterial upstrokes at ~60–70/min in both ABP and PPG.
- So the final 3–4 s before the alarm show a **perfused, non-VT rhythm**. The fast-looking run ended ≥ 4 s before
  the onset.
- Why v1 said VT: the score is the maximum over windows that end 0–4 s before onset. Windows k = 5..8 hold the run.
  There, lead 1 is fast and regular (ACF 0.6) and wide (f_m ≈ 6 Hz), so E ≈ 0.55 and the score is +0.6. The pulse
  veto only uses the *same* window, and there the pulse was absent, not slow and preserved. The recovery after the
  run was never used as evidence.
- Comparison with the true VTs. In case 1 the VT ends 1.8 s before onset, with one sinus beat after it. In case 2 it
  runs until ~0.4 s before onset. In both, the final seconds still contain VT complexes, and the pulse is weak or
  irregular there. So "the alarm is announced while the run is in progress or within ~2 s after it" holds for the
  true VTs.

## What I changed (`iter1.py`, section 6 + `_recovered`)

I added one new evidence term, the **recovered perfusing rhythm at onset**. It is subtracted from every window score
(it applies to the whole alarm):

`rec_term = (1 − max_{k=0..2} E_k) · max(2·R_PPG, 3·R_ABP)`

- `R_ch` is computed on the final 3 s of each pulse channel. Strong upstrokes are local maxima of dP/dt over
  ±0.1 s that reach ≥ 50 % of the patient's typical upstroke (the median over the record of the per-window max
  dP/dt). `R` is the soft AND of three conditions:
  - ≥ 3 strong upstrokes (two full cycles);
  - no gap > 1.5 s (40/min), segment edges included, so the perfusion covers the whole segment right up to onset;
  - no two consecutive intervals < 0.6 s (100/min). A VT that perfuses gives many short intervals in a row; one
    premature beat is not VT.
- The ECG gate is `(1 − max E)` over the windows ending 0–1 s before onset (they cover the last 4 s). If the ECG
  still shows VT at the end, the term is off. This protects case-1-like alarms, where the pulse can look partly
  strong during the VT.
- Weights: ABP 3, PPG 2. That is one unit below the existing pulse veto, because the evidence is indirect (the run
  ended, not that it never happened). It is a penalty, not a veto: an unequivocal ECG VT (E ≈ 1 gives +3.5) still
  stays above 0 after −3. Missing a true VT remains the costliest error.
- The thresholds come from the VT definition and physiology (3 s = 5 beats at 100/min and the analysis window;
  40/min pause limit; 100/min VT limit; the 50 % "pulse preserved" fraction already used in v1). None were fitted.
- Nothing else in v1 was touched. For ECG-only input (Holter), the network behaves exactly like v1.

## Results (run of `iter1.py` on the 6 cases; score = logit[1] − logit[0])

| case | label | v1 | iter1 |
|---|---|---|---|
| 0 | false | +0.60 (wrong) | −1.94 (correct) |
| 1 | VT | +3.20 | +3.18 |
| 2 | VT | +4.78 | +4.78 |
| 3 | false | −6.04 | −7.72 |
| 4 | false | −3.98 | −5.54 |
| 5 | false | −2.08 | −2.28 |

I expect 6/6. Checks:
- The last 5 s or last 10 s only: all 6 correct.
- Gain ×3: all 6 correct.
- ECG-only: case 0 stays VT (+0.84), the same as v1. Without a pulse channel nothing shows the perfused recovery.
  This is the safe-side error.

## Risks and what is still missing

- If a true VT ends ≥ 3–4 s before onset and is followed by a strong perfused rhythm, it loses up to 3 log-odds.
  It is only flipped when the ECG evidence was ambiguous (E ≲ 1).
- The PPG upstroke detector could be fooled by regular motion artefact. That is why PPG gets the lower weight and
  why the ECG gate is required.
- Next step: an ECG-only version of "recovered rhythm" (narrow beats at < 100/min in the final 3 s). Holter
  recordings need it. The current ACF features detect slow narrow-QRS rhythms poorly (narrow spikes plus RR
  variability give an ACF of only ~0.3). They would need an energy envelope or a beat detector first.
