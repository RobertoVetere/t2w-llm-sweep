# REASONING iter1 — WEG 1 hp, 2-pole, 60 Hz, phase A only, 1 s windows

## What I observed

* All 6 windows (5 healthy, 1 BRB) were classified **SE**, with SE logits of +2.2 to +3.8. The BRB logit of the
  faulty window was already positive (+0.69), and all healthy BRB logits were negative (-0.78 to -2.4). So the BRB
  detector was not the main problem. SE was firing on every window and beating BRB.
* **Why SE fired.** For P = 1 the rotation lines are f - f_r = s f (near DC) and f + f_r = 2f - s f, which sits
  just s f below the **2f supply harmonic**. On this phase-A signal that harmonic is very strong (-16 to -22 dB).
  v1 searched f_r from f(1 - s_max) up to f/P = f, so its upper line ran right up to 120 Hz. v1 also checked only
  that the lower line was clear of DC, then used the upper line alone. So the SE "line" it read was the 2f harmonic
  itself: -18 dB against a -48 dB threshold.
* **Noise.** The broadband floor of this sensor is white and high: the median is about -46.5 dB relative to the
  fundamental, flat from 0 to 1600 Hz. Isolated maxima reach about -36 dB, which is what a Rayleigh maximum over
  about 1600 cells predicts. The f-related peaks in the report at 57.62 and 62.38 Hz are shoulders of the
  fundamental's own main lobe; a plain Kaiser FFT does not show them.
* **The BRB evidence is real.**
  * The faulty window has a line at **53.0 Hz, -32.7 dB**. That is 14 dB above the median floor, and the chance of a
    noise cell reaching that level in an 8-cell search is about 1e-7.
  * There is a slip-frequency line at 3.56 Hz (f - f_r = s f for P = 1), so s = 0.059. Then 2 s f = 7.1 Hz and
    (1 - 2s) f = 52.9 Hz, which matches the 53.0 Hz line. The 2f +- s f structure (about 116.4 and 123.75 Hz) agrees.
  * In the healthy windows the low-frequency line sits at 3.0 to 3.8 Hz, so s is about 0.05 to 0.063. That is 1.2 to
    1.5 times the nameplate slip of 0.042. The motor runs near or above its nameplate slip under this alternator.

## What I changed (`iter1.py`)

1. **Harmonic clearance (new helper `harmonic_clear`).** Any line the network reads must be at least one resolution
   (`RES_BINS / T`, the Kaiser main-lobe half width plus half a bin) away from every supply harmonic k f, not only
   from DC and f.
   * The argument is the one v1 already used for the fundamental: inside a harmonic's main lobe the spectrum is that
     harmonic, so no fault line can be read there.
   * Phase A alone (C = 1): every harmonic k >= 0 is excluded.
   * Three-phase space vector (C >= 3): for a balanced supply, harmonic k lands at +k f only if k ≡ 1 (mod 3). If
     k ≡ 2 (mod 3) it lands at -k f, and if k ≡ 0 (mod 3) it cancels. So only DC and k ≡ 1 (mod 3) are excluded.
     This keeps the v1 behaviour on three-phase motors, where the 2f - s f line of a 2-pole machine is clean.
2. **SE detector.**
   * Each of the two lines f -+ f_r is checked for harmonic clearance.
   * If both lines are clear, their average is used. If only one is clear, that line is used alone. If neither is
     clear, that f_r is skipped. If no f_r is testable at all, the output is NO_INFO.
   * For this motor, with 1 s windows, the window can resolve SE only when s f >= 3.7 Hz.
3. **BRB detector.** The same clearance is applied to both sidebands (1 -+ 2s) f. This only matters when 2 s f is
   very large, such as at low supply frequency. Thresholds are unchanged: -45 dB, the floor + 10 dB gate, and the
   12 dB allowance for the upper sideband.
4. **`SLIP_SPAN` 1.5 → 1.8 = 1.5 × 1.2.**
   * Reason: NEMA MG1 / IEC 60034-1 allow the actual rated slip to differ by ±20 % from the nameplate value.
   * On this motor the measured s f reaches 1.5 × the nameplate value, so with the old span 2 s f for a heavily loaded
     window (up to 7.6 Hz) sat right at the edge of the BRB search band (7.56 Hz).
   * The new upper limit is 2 s_max f = 9.1 Hz at 60 Hz. The detector also keeps its existing cut-off one
     resolution below f_r.

No threshold was tuned on these cases. Every frequency still comes from the f0 estimated on the current, plus `P`
and `rated_slip`.

## Expected result on the 6 cases

| case | true | iter1 logits [H, BRB, VU, SE] | predicted |
|---|---|---|---|
| 0 | BRB | [0, +0.69, -100, -1.23] | BRB |
| 1 | H | [0, -1.23, -100, -1.19] | H |
| 2 | H | [0, -0.78, -100, -2.00] | H |
| 3 | H | [0, -0.81, -100, -0.91] | H |
| 4 | H | [0, -0.78, -100, -1.67] | H |
| 5 | H | [0, -1.33, -100, -1.02] | H |

I expect 6/6 correct, with balanced accuracy 1.0. The margins are modest:
* The BRB window is +4.1 dB above the floor + 10 dB gate.
* The closest healthy window is 4.7 dB below the BRB gate and 5.5 dB below the SE gate.

The limit is this sensor's high white floor, about -46.5 dB.

## Checks on other motors (synthetic signals, `synth.py` and `fa.py`)

* **Test grid.** f in {30, 50, 60} Hz, P in {1, 2, 3}, N in {3200, 12800}, C in {1, 3}, with healthy, BRB, SE and VU
  signals.
  * iter1 gets 123/126 right; v1 gets 114/126.
  * iter1 and v1 agree everywhere except P = 1 with C = 1, and P = 1 SE with T = 1 s.
* **The 3 iter1 misses.** All are 2-pole SE with 1 s windows and s f < 3.7 Hz. Both SE lines then lie inside the
  DC and 2f main lobes, so they cannot be measured. v1 "got" these only because it calls every 2-pole phase-A
  window SE.
* **Monte-Carlo healthy runs.** I ran 40 noisy healthy windows for each of 5 configurations. v1 gives 40/40 false SE
  for the 2-pole single-phase case; iter1 gives no false alarms in any configuration.

## Known limitation (for later iterations)

For a 2-pole machine in a single phase, the second-order eccentricity line |f - 2 f_r| = (1 - 2s) f falls exactly
on the lower BRB sideband. The upper-sideband check (U + 12 dB) is the only thing that separates them. With
three phases the two separate by sequence (the eccentricity line is at -(1 - 2s) f), but this is not exploited yet.
