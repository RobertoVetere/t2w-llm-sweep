# REASONING iter1 (WEG 1 hp, 2 poles, 60 Hz, phase A only, 1 s windows)

## What I observed

1. **All 6 windows were called SE, and the cause is the 2nd supply harmonic, not eccentricity.**
   For P = 1 the eccentricity lines f ± f_r are at s·f (≈ 2 Hz) and 2f − s·f (≈ 117.6 Hz). With T = 1 s the
   fundamental's main lobe half-width is RES_BINS/T = 3.7 Hz, so 2f − s·f lies **inside the main lobe of the
   2nd harmonic at 120 Hz**, which is −15 … −22 dB in phase A of this motor (a phase current is real, so
   every supply harmonic appears at +k·f). The SE search (offsets f_r ∈ [f(1−s_max), f]) read the 120 Hz lobe
   as the upper SE line (lower line s·f < 3.7 Hz is unmeasurable, so v1 used the upper one alone) → SE
   margin +14 … +19 dB on every window.
2. **The BRB window was missed by 0.04 dB.** Its best twice-slip sideband pair is a lower line at f − 6.7 Hz
   (−36.3 dB, s ≈ 0.056) with the upper one at −48 dB (passes the "upper ≤ 12 dB weaker" check). It is 9 dB
   above the −45 dB BRB threshold but the floor gate (median floor −46.3 dB + 10 dB) was −36.3 dB. Its
   "line − floor" is +10.0 dB; for the 5 healthy windows the best value in the same search is −1.1 … +6.8 dB.
3. The measurement is noisy: the broadband floor around f is only −40 … −47 dB below the fundamental
   (16-bit quantisation is not the cause; the noise is real), so with 1 s nothing finer than ~3 dB can be
   resolved. The f ± 2.4 Hz "peaks" in the report are the Kaiser main-lobe shoulders of f, not lines.

## What I changed (iter1.py)

1. **Supply-harmonic clearance (`harmonic_clear`)**, used by SE and BRB: a candidate line within RES_BINS/T of
   a harmonic k·f (k ≥ 2) is not measurable *if that harmonic itself is above the detector's threshold*
   (inside the lobe the reading is the harmonic's leakage; a harmonic weaker than the threshold cannot lift a
   reading above it, so it does not block). In SE, each side is now used only if it is clear (both → mean,
   one → that one, none → NO_INFO). Effect: P = 1 short windows no longer turn the 2nd harmonic into SE;
   for P ≥ 2 nothing changes (f + f_r ≈ 1.5f, 1.33f… never near a harmonic); for 3-phase the 2nd harmonic is
   negative-sequence (at −2f in the space vector) so it normally does not block. With P = 1 and T = 1 s SE is
   essentially unobservable (s·f < resolution); with T ≥ 2 s it is observable again through the clear lines.
2. **BRB floor margin from a false-alarm rate instead of a fixed 10 dB (`floor_margin`).** Rayleigh noise:
   the largest of M independent cells exceeds the median by `10·log10(ln(M/PFA)/ln 2)` dB with probability
   PFA. M = searched offset span · T / ENBW (ENBW computed from the window, 1.80 bins), PFA = 1 %.
   For this 1 s search (3.9 Hz span, M ≈ 2.2) the margin is 8.9 dB; for 4 s windows (M ≈ 10–30) it is
   10.0–10.6 dB and is capped at the former 10 dB, so long-window behaviour is unchanged. The old 10 dB came
   from assuming M ≈ 100 cells, which is too strict for short windows.
   Thresholds BRB_THR_DB, the slip range, and the VU detector are unchanged.

## Checks
- On a synthetic sweep (P = 1, 2, 3; 30/50/60 Hz; 1/2/4 s; 1 and 3 phases; healthy/BRB/SE) the decisions of
  iter1 equal v1 everywhere for P ≥ 2. For P = 1 the healthy and BRB windows that v1 called SE (because of
  the 2nd harmonic) are now correct; SE with P = 1 is detected at 2 s and 4 s but not at 1 s (unresolvable).

## Expected result on these cases
logits (H, BRB, VU, SE):
case 0 BRB → [0, +0.18, −100, −2.27] **BRB**; cases 1–5 Healthy → BRB −1.67/−0.69/−1.07/−1.38/−0.35, SE
−1.1 … −2.1 → **Healthy**. 6/6, balanced accuracy 1.0.

Caveat (honest): the BRB call has only ~1.1 dB of margin over the floor gate and the healthy window 5 is
2.1 dB below it; with a −40 dB noise floor in 1 s windows this motor is at the edge of what MCSA can resolve.
The implied slip (≈ 0.056 at 75 % load vs rated 0.042) is high but inside the 1.5×rated search span; if
later BRB windows are missed, the next lever is more data per decision (longer windows), not lower
thresholds.
