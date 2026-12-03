# STOP — iteration 2 (WEG 1 hp, P = 1, 60 Hz, phase A only, 1 s windows)

## State
`iter1.py` (accepted, `check_iter1.json`) already classifies all 6 cases correctly (balanced accuracy 1.00):

| case | true | logits (H, BRB, VU, SE) | predicted |
|---|---|---|---|
| 0 | BRB | 0, +0.46, -100, -1.92 | BRB |
| 1-5 | Healthy | 0, -0.64 .. -1.50, -100, -1.03 .. -1.61 | Healthy |

There is no remaining error on these cases. The only change that was physically required (the SE detector reading the
2 f supply harmonic as the (2 - s) f eccentricity line when P = 1 and s f is below the window resolution) was made
in iteration 1.

## What I checked for a further, physically justified improvement
1. **BRB margin (+2.8 dB on case 0).** It is set by the floor gate (local median + 10 dB), not by the absolute
   -45 dB threshold (case 0's lower sideband is -34.3 dB, 10.7 dB above it). Healthy cases on this rig carry
   spurious lines at -39.7 .. -43 dB in the same 2 s f band (rig/alternator modulation, also visible at many other
   offsets), so the absolute threshold alone would call them BRB; the floor gate is what separates them (healthy
   cases sit 3.8 .. 9 dB below it). Lowering the gate to the Rayleigh value for the small number of independent
   cells in a 1 s search (~5 dB) would turn case 5 (+6.1 dB over its floor) into a false BRB: those healthy lines are
   discrete, not Gaussian noise, so the 10 dB value is the right physical choice. Raising it would lose case 0.
   Any retune of this gate would just be fitting it to these 6 windows.
2. **Independent confirmation of the broken bar** (the next step suggested in REASONING_iter1). At the slip implied
   by case 0's lower sideband (s ~ 0.06) I read the companion lines (1 + 2s) f, (1 - 4s) f, (3 - 2s) f and
   (5 - 4s) f (analysis/a5.py): -55.8, -55.3, -46.6 and -43.3 dB, all at or below the floor (-47.1 dB) or no larger
   than in the healthy cases. With a 1 s window and a lightly coupled 2-pole rotor they are not measurable, so a
   confirmation rule would only *remove* the correct detection on case 0; it cannot be justified as an improvement here.
3. **Slip estimate to pin 2 s f.** With P = 1 the rotation lines s f and (2 - s) f are within s f (< 3.7 Hz =
   one resolution lobe) of DC and 2 f, and the rotor-slot count is unknown, so slip cannot be measured from a 1 s
   phase-A window. The search span 2 * 1.5 * rated_slip * f stays the physically right bound.
4. **Side effects of iter1 on other motors.** The harmonic-clearance mask only acts when f +- f_r falls within one
   resolution lobe of DC or k f (k >= 2), which happens only for P = 1; for P >= 2 the logits equal the base network
   (verified on synthetic 1- and 3-phase signals in analysis/a4.py). The BRB and VU detectors are unchanged.

## Conclusion
No further change has a physical explanation that is not a retune to these six windows, so I am not writing
`iter2.py`. `iter1.py` stays the deployed network; expected result on these cases: 6/6 (case 0 BRB, cases 1-5 Healthy).
Known limitation to keep in mind: on this rig the BRB margin is ~3 dB and SE is undetectable for P = 1 with 1 s
windows (window physics); longer windows (>= 2 s) would be the real fix, not a weight change.
