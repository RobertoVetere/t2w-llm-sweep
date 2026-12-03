# REASONING — iteration 1 (WEG 1 hp, P = 1, 60 Hz, phase A only, 1 s windows)

## What I observed
- All 6 cases were predicted **SE**, with SE logits 2.3 to 3.8, i.e. 14 to 23 dB above the SE gates.
- On this motor the BRB detector was already mostly right: case 0 (BRB) BRB logit +0.46 (margin +2.8 dB), the
  five healthy cases -0.64 to -1.50 (3.8 to 9 dB below the gate). BRB lost only because SE scored higher.
- Why SE fires: for P = 1 the rotation frequency is f_r = (1 - s) f, so the eccentricity lines are
  f - f_r = s f (next to DC) and f + f_r = (2 - s) f, only s f ≈ 1.5 to 3.8 Hz below **2 f**. With a 1 s window the
  resolution lobe is RES_BINS/T = 3.68 Hz, so (2 - s) f cannot be told apart from 2 f. The base code dropped the
  lower line when it was too close to DC and then used the **upper line alone**, which was the 2 f supply/sensor
  harmonic. On this rig 2 f is very strong (-16 to -22 dB in every case, with 4 f and 8 f also present, which points to
  saturation or sensor non-linearity), so it was read as a massive eccentricity line.
- The 57.6 / 62.4 Hz "peaks" in the report (±2.38 Hz, ≈ -31 dB, same in every case whatever the load) are the first
  sidelobe of a Hann window (-31.5 dB at 2.36 bins) in the report tool, not machine lines. With the network's Kaiser
  window they do not exist.
- Case 0 has a clear lower sideband at 52.7 Hz (-33 dB re f, about 14 dB above the floor median), 2 s f ≈ 7.2 Hz
  (s ≈ 0.06, within the 1.5 × rated-slip search span); its upper partner is ~12 dB weaker. Healthy cases have their
  largest lines in the same band at -39.7 to -47.5 dB (floors -45 to -49 dB).

## What I changed (only the SE detector)
- New helper `clear_of_harmonics`: a candidate line is measurable only if it is at least one resolution lobe
  (RES_BINS/T, beyond which Kaiser leakage is < -70 dB) away from DC and from every supply harmonic k·f, k ≥ 2.
  Physical argument: supply harmonics come from saturation, supply distortion and the sensor; they exist in healthy
  machines and are not eccentricity.
- In `se_logit`, each side (f - f_r, f + f_r) is used only if it passes that test: both → average, one → that one,
  none → offset ignored; if no offset is usable, SE = NO_INFO (no evidence, cannot beat Healthy).
- No threshold changed, nothing hard-coded: everything follows f (measured), P and T.

## Effect on other motors (checked on synthetic signals, base vs iter1)
- P ≥ 2: f ± f_r is at least f/4 away from any k·f, so the mask never triggers; logits identical to the base for
  Healthy / BRB / SE / VU, 1- and 3-phase.
- P = 1 with 4 s windows (res 0.92 Hz < s f): an injected SE line is still detected (logit +2.3), while a healthy or BRB
  signal with a 2 f harmonic no longer gives a false SE (base: +4.7).
- P = 1 with 1 s windows: SE is honestly undetectable (NO_INFO) — the physics of the window does not allow it. This is
  a known blind spot, not a regression in information.

## Expected result on these cases
| case | true | logits (H, BRB, VU, SE) | predicted |
|---|---|---|---|
| 0 | BRB | 0, +0.46, -100, -100 | BRB |
| 1-5 | Healthy | 0, -0.64..-1.50, -100, -100 | Healthy |

6/6 (balanced accuracy 1.0). Risk: the BRB margin on case 0 is only +2.8 dB, set by the floor gate (floor median
+ 10 dB); the healthy cases are 3.8 dB or more below it. This motor's spectrum is noisy (many -38 to -42 dB spurious lines,
a 60 ± 25 Hz modulation probably from the alternator drive), so a weaker broken bar or lighter load could fall below
the gate. A possible next step, if more BRB errors arrive: add independent confirmation (e.g. (1 ± 4s) f or (3 - 2s) f
lines, or a slip estimate from the rotor-slot harmonics) rather than lowering the gate.
