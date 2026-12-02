# REASONING iter1

## What I observed (analysis scripts: analyze1.py, analyze2.py, analyze3.py, eval1.py)
- The 3 ball-fault windows (all 1750 rpm) have **no usable ball lines** in v1's z-scored envelope
  spectrum: z at BSF / 2xBSF / 4xBSF is ~0-1. Their envelope spectra are smeared, with many
  chance-level peaks (max z 3.7-4.4 per band, at non-physical or shaft-related frequencies).
- v1 called #0 and #1 OR only because chance peaks near BPFO / 2xBPFO reached z ~3.2-3.7,
  just above TAU = 3. These are not race-fault-strength lines (a real race fault is expected to
  stand far above the tallest random bin).
- What #0 and #1 do show unmistakably is **impulsiveness**: excess kurtosis of the 1-3 kHz band
  is 6.4 and 9.7 (3-6 kHz: 5.0 and 6.9). All 5 healthy windows have |excess kurtosis| <= 0.74 in
  every band (the 6-10 kHz band sits at -1.3: a steady 8.4 kHz tone, kurtosis of a sine = -1.5).
- #2 (7-mil ball fault) is **not impulsive** (kurtosis ~0 in the energetic bands, crest factor
  3.9 = healthy). Its only distinctive features are ~4-5x more energy in 1-3 kHz and a resonance
  near 2.8 kHz - both absolute-level / machine-specific, so not usable in a transferable net.

## What I changed and why (`iter1.py`, class `Net(rpm)`)
- v1 is kept entirely (IR, OR and Normal logits unchanged; same filter bank, same fault orders
  from `t2w_base.fault_orders()`).
- New feature: excess kurtosis kappa_k = E[y^4]/E[y^2]^2 - 3 of each band-passed signal
  (reusing v1's filter bank). Physical reference: any Gaussian (healthy, many random small
  contacts) vibration gives 0 regardless of gain/bandwidth/machine; a burst signal with duty
  cycle d gives 3(1/d - 1). KAPPA0 = 3 corresponds to impacts ringing half of the time (d = 0.5).
- B logit = max(v1 ball-line score, ZC * min(1, max_k kappa_k / KAPPA0)), with
  ZC = sqrt(2 ln F) = 3.57 (F = 595 envelope bins): the expected height of the tallest bin of a
  featureless z-scored spectrum. Rationale: a ball defect produces impacts but irregular
  periodicity (spin-axis wander, load-zone entry/exit at cage speed), so "impulsive + no race
  line above chance level" is attributed to the ball. Race classes keep priority whenever their
  template score exceeds chance level ZC, which is what v1 relies on for genuine IR/OR faults.
- No false alarms by construction: B exceeds TAU only if some band has kappa > 3*TAU/ZC = 2.52,
  i.e. strongly non-Gaussian.

## Expected result on these cases
| # | true | iter1 | logits N/IR/B/OR |
|---|---|---|---|
| 0 | B | **B** | 3.00 / 1.04 / 3.57 / 3.35 |
| 1 | B | **B** | 3.00 / 1.41 / 3.57 / 3.20 |
| 2 | B | Normal (miss) | 3.00 / 1.00 / 2.86 / 1.87 |
| 3-7 | Normal | Normal | B <= 0.88 |
7/8 correct, balanced accuracy over {Normal, B} = (1 + 2/3)/2 = 0.83 (v1: 0.50).
#2 is deliberately not forced: nothing scale-free distinguishes it (its B 2.86 comes from
kappa = 2.4 in the low-energy 10-16 kHz band, which I do not trust).

## Risks for IR/OR (no examples here)
- IR/OR faults are impulsive too. If their template score is below ZC = 3.57 (weak lines) they
  now become B instead of IR/OR; if it is below TAU (v1 missed them anyway) they become B
  instead of Normal (an alarm, wrong class). Strong race faults (score > 3.57) are unchanged.
- Margin on #0 is thin (B 3.57 vs OR 3.35). A natural next step: ball-specific evidence such as
  FTF (cage) modulation of the impact energy, or requiring race lines to be supported by a
  harmonic series before letting them override the impulsiveness verdict.
- Kurtosis can be raised by a single non-bearing transient (knock, electrical spike); a
  sub-window median of kurtosis would make the detector require repeated impacts.
