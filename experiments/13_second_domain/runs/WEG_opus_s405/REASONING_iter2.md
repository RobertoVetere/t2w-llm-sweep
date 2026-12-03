# REASONING iter2: WEG 1 hp, 2 poles, 60 Hz, phase A only, 1 s windows

## Starting point
iter1 classifies all 6 cases correctly (`report_iter1.md`, balanced accuracy 1.0). So iter2 does not need to fix
anything on these cases. I looked for (a) more physical evidence that would widen the narrow BRB margin
(+0.24 logit), and (b) side effects of iter1's changes on the other motors the network serves. My analysis scripts are in `ana2/`.
None of them is used by the network.

## What I observed

1. **I found no extra physical evidence of the fault in this window.**
   - Rectangular-window modulation spectra (`ana2/b2.py`): the BRB case has an excess on the lower side over 2-4.5 Hz,
     at about -37 to -40 dB, against -45 to -55 dB on the upper side. A 1 s window cannot tell whether this is one
     2sf line that wanders, or 2sf plus 4sf. A comb over (1 - 2ks)f with k = 1, 2 at a single slip did not fit
     consistently (D at the 2sf implied by the 4.3 Hz line is small), so I did not add one.
   - Supply-harmonic neighbourhoods 2f, 3f, 5f, 7f (`ana2/b3.py`, `b4.py`): the BRB window has a larger 3rd harmonic
     (-24.5 dB against -33 to -41 dB) and a smaller 5th harmonic. Both peaks sit exactly at 3f and 5f (offset < 0.03 Hz),
     not at (3 - 2s)f or (5 - 4s)f. The 3rd and 5th harmonics come from the supply and from saturation, so they say nothing about the cage.
     Using them would mean copying a property of this recording, not physics. I rejected it.
   - The ±2.38 Hz "peaks" around 60 Hz in every report sit at the same place at 50 % and at 75 % load.
     They are the shoulder of the Kaiser-70 dB main lobe of the fundamental (half-width 3.2 Hz at T = 1 s), not slip lines.
   - Slip cannot be measured from this current. For P = 1 the rotation lines are at s·f (≈ 1.3-1.9 Hz, near DC) and
     at 2f - s·f (inside the 2nd-harmonic lobe). The bar count needed for the slot harmonics is unknown.
     So the 2sf search band cannot be narrowed from the signal.
   - The evidence in this window is only about 2.5σ above the rig's asymmetry noise (11.6 dB over the median
     |L - U|). Any threshold moved to widen that margin would be tuned to these 6 windows, so I left the gates
     as they were.

2. **iter1 has a regression on other motors.** iter1 only accepts a broken bar through the asymmetry
   D = |L| - |U|, with threshold -51 dB. That threshold assumes a typical U/L = 0.5. When inertia is low, the speed ripple
   makes the upper sideband nearly as large as the lower one. Then D collapses:

   | synthetic case (`ana2/synth2.py`) | v1 | iter1 | iter2 |
   |---|---|---|---|
   | BRB -40 dB, U/L = 0.8, 3-phase 4 s | BRB 0.83 | **Healthy** -0.49 | BRB 0.83 |
   | BRB -38 dB, U/L = 0.9, phase A, 1 s, P = 1 | BRB 1.17 | **Healthy** -1.20 | BRB 1.17 |
   | BRB -44 dB, U/L = 0.7, 4 s | BRB 0.16 | **Healthy** -0.56 | BRB 0.17 |

   v1 detected these. The task requires that the network's behaviour on all classes be preserved on the other motors.

## What I changed (only `brb_logit`; VU, SE, features and modulation spectrum are unchanged)

I added a **near-symmetric path** next to iter1's asymmetry path. The BRB margin is the larger of the two
margins, because a broken bar shows either kind of evidence depending on inertia. The new path uses only v1's criteria,
with v1's numbers:
- the lower line must be above the one-bar level **-45 dB** (v1's `BRB_THR_DB`);
- the upper line confirms it within v1's **12 dB** allowance (score = min(L, U + 12 dB), as in v1);
- **|L| ≥ |U|** is required. The upper sideband of a broken bar comes from the lower one through the speed ripple and
  is attenuated by inertia, so it is never the larger of the two. A pair whose upper line dominates is not a cage fault;
- the line must stand **10 dB** (v1's `FLOOR_MARGIN_DB`) above the *level* floor of the modulation spectrum. The floor is the median
  amplitude over both sides, res ≤ |d| ≤ f0/2. This is the same band as iter1's asymmetry floor. This margin is *not*
  reduced for the narrow search band (which would give 5.3 dB), on purpose. A symmetric pair carries no asymmetry evidence and could be a load oscillation, so it must rise
  above the drive's broadband load/supply modulation by the full v1 margin. On this rig, whose floor is about -45 dB,
  that means above about -35 dB.

On a clean motor (low modulation floor), a strong pair in the 2sf band with L ≥ U goes back to v1's decision (BRB).
On a rig with strong modulation noise like this one, the 10 dB gate keeps the rig's symmetric pairs Healthy.

## Expected result on these cases (verified by running `iter2.Net`)

| case | true | asym path | sym path | BRB logit | SE logit | predicted |
|---|---|---|---|---|---|---|
| 0 | BRB | +0.24 | -0.56 | +0.24 | -1.67 | BRB |
| 1 | H | -3.37 | -1.07 | -1.07 | -1.75 | H |
| 2 | H | -1.35 | -1.06 | -1.06 | -1.97 | H |
| 3 | H | -1.28 | -1.34 | -1.28 | -1.86 | H |
| 4 | H | -0.90 | -0.84 | -0.84 | -1.69 | H |
| 5 | H | -0.50 | -0.33 | -0.33 | -3.18 | H |

All 6 are expected to be correct (balanced accuracy 1.0), the same as iter1. Margins:
- The BRB case's margin is unchanged (+0.24, i.e. 1.4 dB) and still narrow. It still flips to Healthy if the window is cropped by 200 samples at the start, as in iter1.
- The healthy margins shrink a little, because the symmetric path sees the rig's -38 to -41 dB symmetric pairs. The closest is case 5, at 2.0 dB below the gate (iter1: 3.0 dB).
- Cropping 50-200 samples at either end keeps all 5 healthy windows Healthy.

## Behaviour on other motors (`ana2/synth2.py`)
- Every v1/iter1 synthetic check gives the same decision as iter1: healthy 3-phase and 1-phase, BRB in 1-phase and 3-phase,
  inverter 15 Hz, reversed phase sequence, VU 3 %, SE (P = 2 and P = 1), amplitude ×1000, and the 2nd harmonic with P = 1 (Healthy).
- Low-inertia BRBs (U/L 0.7-0.9) are detected again, as in v1.
- **Trade-off, chosen on purpose:** a strong, clean, symmetric modulation in the 2sf band (for example 7.3 Hz at -38 dB on a
  quiet motor) is again called BRB, as v1 did; iter1 called it Healthy. From one window it cannot be told apart from a
  low-inertia broken bar. Of the two errors, missing a broken bar is the worse one, and it is v1's documented behaviour.
- Remaining limitation: an exactly symmetric BRB (U = L, zero inertia, a degenerate case) passes only when noise makes L ≥ U
  at the peak bin.
