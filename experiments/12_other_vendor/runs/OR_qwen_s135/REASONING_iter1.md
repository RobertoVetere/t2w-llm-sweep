# REASONING — iteration 1 (adding the outer-race detector)

## What I observed

`report_v1.md` showed the OR window (7 mils, 1730 rpm) classified as Normal because the OR
logit is hard-wired to −10 (no detector). I re-analysed the 6 windows of `cases.npz` with the
same envelope-spectrum front end as v1 (band-pass → rectify → low-pass at 1500 Hz → 8-phase
Fourier → per-band z-score; analysis script `analyze.py`), at every candidate fault order:

| | z at BPFO | z at 2×BPFO | z at 3×BPFO | worst z at any other order |
|---|---|---|---|---|
| OR case (1730 rpm) | **11.7** | **6.9** | **3.4** | 3.4 (at "2×BPFI" = 10.83 orders, which is actually the same 3×BPFO peak — 10.75 vs 10.83 orders — and that slot is used by no template) |
| 5 healthy windows | 0.02–0.68 | 0.06–0.56 | 0.08–0.39 | ≤ 0.58 at any template slot |

Additional observations:

1. **The signature is textbook outer race.** An outer-race defect is stationary in the housing
   frame and the accelerometer is bolted to the housing, so every ball hits the defect once per
   ball-circuit: the vibration envelope is an impulse train at BPFO (3.585× shaft = 103.4 Hz at
   1730 rpm). The z-scored envelope spectrum of the fault window shows exactly that comb:
   11.7 / 6.9 / 3.4 at 1×/2×/3× BPFO, strongest in the 3–6 kHz band (the structural resonance
   the impacts excite), with nothing else above 0.8.
2. **Healthy windows carry a spurious tone at ≈4× shaft** (114–116 Hz, z up to 5.0 in the
   3–6 kHz band). It is not at any fault order, so v1's slot-based readout ignores it — but it
   matters for template design (see below).
3. **v1's healthy-side margins are large**: its IR/B scores are ≤ 0.33 against TAU = 3, so
   there is no pressure to touch the Normal/IR/B paths — and there are no IR/B examples here,
   so those paths must be preserved exactly.
4. **Near-degeneracy**: 3×BPFO (10.75 orders) almost coincides with 2×BPFI (10.83 orders).
   v1's IR template already skips 2×BPFI for this reason ("armonicos elegidos para no
   solaparse"); my OR 3×BPFO slot therefore must not be reused by the IR template (it is not).

## What I changed, and why

`iter1.py` = v1's `HandNet` with **one added score channel and one rewired head row**:

1. **New OR template** `[(BPFO, 1.0), (2×BPFO, 1.0), (3×BPFO, 0.5)]`, all orders read from
   `t2w_base.fault_orders()` (nothing hard-coded, so a geometry change propagates).
   - Frequencies: BPFO and its harmonics, because a stationary defect produces a periodic
     impulse train at BPFO; the harmonic comb in the envelope spectrum decays with order,
     hence the 0.5 weight on the 3rd harmonic (same convention as v1's 0.5 sideband weights).
   - **No 1×-shaft sidebands**: the OR defect does not revolve with the shaft, so there is no
     shaft-rate amplitude modulation (unlike IR, where sidebands at BPFI±1 are expected).
   - **No FTF sidebands (BPFO±FTF)**: BPFO+FTF = 3.98 orders sits only ~0.5 Hz from the
     4×-shaft tone (4.00 orders) that the healthy baseline shows (z up to 5). A sideband slot
     there would risk false alarms for negligible gain — FTF (load-zone) modulation is weak
     for a housing-mounted accelerometer on a ball bearing. This is the same
     "avoid collisions with non-fault tones" principle v1 already applied.
2. **OR logit wired to the OR score** (head row `Wh[3,2] = 1.0`, bias 0) instead of the
   constant −10. Classification logic is unchanged from v1: Normal logit = TAU = 3.0, fault
   logits = their template scores, so a fault is declared iff its z-scored template peak
   exceeds 3 — the a-priori 3-sigma rule on the per-band z-scored envelope spectrum, kept
   exactly as v1 (inspection of the cases confirms the margin: 0.34 worst healthy vs 7.48
   fault vs 3.0 threshold).
3. **Normal / IR / B paths untouched** (same weights, same slot order). Verified: iter1's
   Normal/IR/B logits are **bit-identical to v1 on all 6 windows** (max diff 0.0), so
   v1's never-false-alarm behaviour and its IR/B detectors are preserved by construction,
   not just by hope.
4. **Robustness guard (no behaviour change in range)**: a template harmonic whose frequency
   falls outside the 5–600 Hz envelope grid at the given speed is dropped (class weights
   renormalised; if a whole class is unresolvable, its score is pinned to 0 so it cannot
   fire). v1 has a latent `IndexError` at construction above ~2216 rpm (3×BPFI > 600 Hz);
   this guard makes the net portable to other speeds as required. For every speed at which
   v1 builds, iter1's weights for Normal/IR/B are identical to v1's.

No fitting, no optimisation, no case statistics in the weights: every weight is a formula
(filter design, Fourier basis, one-hot gathers, harmonic weights) and the only thresholds are
TAU = 3.0 (a-priori 3-sigma, v1's) and tol = 1%+1 Hz (one grid bin + speed tolerance, v1's).

## Expected result on these cases

- **OR window (case 0)**: OR score = weighted mean of the best-band z at 1×/2×/3×BPFO
  ≈ (11.7 + 6.9 + 0.5·3.4)/2.5 ≈ **7.5** → OR wins by ~2.5× over TAU. ✔
- **5 healthy windows**: OR scores 0.02–0.34, IR ≤ 0.29, B ≤ 0.33, all ≪ 3.0 → **Normal
  wins in all five** (largest margin: 3.0/0.34 ≈ 9×). ✔
- Expected: **6/6 correct** (balanced accuracy 1.0). Measured: 6/6, as above.

Cross-checks (separate script `check.py`): 12/12 on physics-based synthetic windows —
OR impulse trains at 3 speeds (incl. a weak one, score 3.87 still > 3), IR trains with
1×-shaft sidebands at 2 speeds (IR 4.3–4.6, OR leak only 1.2–1.8 < 3), B trains at 2 speeds
(5.7–6.1), and healthy windows with 1×/2×/4×-shaft tones plus band noise (max score 0.54).
