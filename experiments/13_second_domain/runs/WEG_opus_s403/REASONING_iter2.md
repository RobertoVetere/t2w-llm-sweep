# REASONING iter2: WEG 1 hp, 2-pole, 60 Hz, phase A only, 1 s windows

## What I observed

* iter1 classifies all 6 cases correctly (balanced accuracy 1.0), so there is no misclassification left to fix.
* I looked at the BRB decision of iter1 in detail (`ana3.py`). The faulty window (case 0) passes because of a
  coincidence:
  * At the best offset 2 s f = 6.64 Hz, the lower sideband (1 - 2s) f is at -32.7 dB.
  * The upper sideband (1 + 2s) f is at -44.6 dB, which is 11.9 dB weaker.
  * The v1 confirmation rule `min(L, U + 12 dB)` allows the upper line to be at most 12 dB weaker than the lower
    one. So case 0 sat 0.1 dB from the point where that rule takes over. At the neighbouring offsets (7.2 to 7.6 Hz)
    the upper line is 14 to 17 dB down, and the rule already cuts the score there.
  * A slightly larger inertia or a 1 dB noise dip on the upper line would have turned this confirmed broken bar back
    into "Healthy".
* In all 5 healthy windows the BRB score is limited by the lower line itself (-40.1 to -46.5 dB), not by the
  upper-line rule. Their margins come from the floor gate and the absolute threshold only.

## Physics of the upper sideband

* A broken bar creates a backward rotor field at slip frequency. That field induces the lower line (1 - 2s) f
  directly.
* The upper line (1 + 2s) f exists only through the 2 s f torque ripple. That ripple produces a speed ripple of
  about T_r / (2 s ω J), so the upper line scales roughly as 1/J.
* Bellini et al. (IEEE TIA 2001) show that the **sum** of the two sidebands does not depend on inertia, and that
  the high-inertia limit sends everything to the lower line, with the upper line going to zero.
* This motor drives an alternator, a high-inertia load for a 1 hp machine. A 12 dB weaker upper line is therefore
  exactly what physics predicts.
* A fixed "upper line no more than X dB below the lower line" rule therefore has no physical basis. It rejects
  high-inertia drives, and the 12 dB value was arbitrary.
* The standard MCSA severity tables also grade the lower sideband alone ("dB down" of (1 - 2s) f).

## What I changed (`iter2.py`, BRB detector only)

1. **BRB score = the lower sideband alone.** The `BRB_UPPER_ALLOW_DB` confirmation is removed.
   * Protection against noise spikes is unchanged. It comes from the Rayleigh floor gate (median + 10 dB) and the
     absolute -45 dB threshold.
   * The threshold derivation still holds. It assumed half of the backward-field current goes to the lower line;
     with high inertia the lower line gets all of it, so the -45 dB threshold is, if anything, conservative.
2. **Harmonic clearance is required only for the line actually read**, the lower one.
3. **Why a lone line at (1 - 2s) f cannot fake a broken bar.** For P = 1 on one phase, the only other line that can
   sit there is the second-order eccentricity line |f - 2 f_r|.
   * Its permeance term is about dd²/2, independent of the static offset, with dd ≈ 0.1 the inherent dynamic
     eccentricity.
   * Multiplied by I_mag/I_1 (0.4 to 1), this gives about -52 to -46 dB, below -45 dB.
   * In three-phase space-vector use this line is negative-sequence anyway, so it does not appear on the side being
     searched.

Nothing else changed: the fundamental estimate, the floor, the SE, the VU, the slip span and the thresholds are all
as in iter1. Every frequency still comes from the estimated f0 together with P and rated_slip.

## Checks

* **These 6 cases.** The logits are identical to iter1: [0, +0.69, -100, -1.23] for the BRB window, and BRB logits of
  -0.78 to -1.33 for the healthy windows. The BRB decision no longer depends on the upper line.
* **Synthetic grid (`synth2.py`).**
  * Grid: f ∈ {30, 50, 60} Hz, P ∈ {1, 2, 3}, N ∈ {3200, 12800}, C ∈ {1, 3}, with classes H, BRB, VU and SE.
  * I added a new "high-inertia BRB" class, with the upper line 30 dB under the lower one, and an SE second-order
    line at -50 dB.
  * Results: iter2 gets 159/162 and iter1 gets 123/162.
  * iter1 misses every high-inertia BRB; iter2 catches all of them.
  * The 3 remaining misses are the known 2-pole SE windows of 1 s where s f is smaller than the resolution. Both SE
    lines then fall inside the DC and 2f lobes, so they cannot be measured with this window.
* **Monte-Carlo healthy runs (`fa.py`).** 5 configurations × 40 noisy healthy windows: no false alarms for either
  iter1 or iter2.

## Expected result on the 6 cases

6/6 correct (balanced accuracy 1.0):

| case | true | iter2 logits [H, BRB, VU, SE] | predicted |
|---|---|---|---|
| 0 | BRB | [0, +0.69, -100, -1.23] | BRB |
| 1 | H | [0, -1.23, -100, -1.19] | H |
| 2 | H | [0, -0.78, -100, -2.00] | H |
| 3 | H | [0, -0.81, -100, -0.91] | H |
| 4 | H | [0, -0.78, -100, -1.67] | H |
| 5 | H | [0, -1.33, -100, -1.02] | H |

The BRB margin is +4.1 dB, set by the floor gate: the sensor's white floor is about -46.5 dB. The closest healthy
window is 4.7 dB below the gate.
