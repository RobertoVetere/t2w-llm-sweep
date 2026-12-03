# REASONING — iteration 1 (adding the outer-race detector)

## 1. What I observed

From `report_v1.md` and from my own re-analysis with the v1 pipeline (`analyze.py`,
separate tool): the 6 windows were run through the v1 envelope chain
(band-pass bank → |·| → decimation → z-scored envelope spectrum per band,
LayerNorm over the 595 Hz bins of each band) and I evaluated the z-value inside
every characteristic-frequency slot (±1 % + 1 Hz tolerance, as in v1), taking the
max over bands.

**Failed window (case 0, OR fault, 14 mils, 1750 rpm).** The envelope shows a
clear peak at **BPFO = 3.585×fr = 104.6 Hz with z = 3.34** (band 1000–3000 Hz),
i.e. just above the a-priori 3σ threshold. The 2nd harmonic 2×BPFO = 209 Hz is
weak (z = 0.36) and the ±1× sidebands are z = 1.52 / 0.94. There is also raised
1×/2× shaft tone energy (z ≈ 2.7/2.6), but a shaft tone is **not** an
OR-specific signature (unbalance/misalignment produce it too), so it must not
be used as a fault slot. v1 predicted Normal because its OR logit is the
constant −10 — v1 simply has no OR detector.

**5 healthy windows (1730/1750 rpm).** At every characteristic frequency of all
three fault templates the z-values are small: max over OR slots **≤ 0.51**,
IR slots ≤ 0.58, B slots ≤ 0.53. (The large 4.3 max-z that appears in one
healthy window sits at a non-characteristic frequency in the 3000–6000 band and
cannot trigger any fault slot.) The healthy machine is consistent with white
noise at the characteristic frequencies, ~5× below the 3σ threshold.

**Key quantitative gap:** healthy ≤ 0.58 vs OR fault 3.34, threshold 3.0 in
between → an OR detector on BPFO-family slots fixes the miss without touching
the healthy margin.

## 2. What I changed (and why)

Only the OR branch of v1's head changed; the front end (filter bank,
rectification, decimation, Fourier projections, z-score, slots of IR and B,
IR/B weights, Normal logit) is byte-for-byte the v1 construction.

1. **New OR template, all orders from `t2w_base.fault_orders()`**
   (via `or_template()` in `iter1.py`):
   `(BPFO, 1), (2·BPFO, 1), (BPFO−1, 0.5), (BPFO+1, 0.5)`.
   *Physical argument:* an outer-race defect is stationary in the housing;
   each of the 9 balls strikes it once per shaft revolution, so the impact
   repetition rate is BPFO·f_shaft and the envelope spectrum carries BPFO and
   its harmonics. The impact amplitude is modulated once per revolution by the
   rotating load zone → ±1× shaft sidebands around each harmonic (the same
   sideband logic v1 already uses for IR).
   **3·BPFO is deliberately excluded:** for the 6205 geometry
   3·BPFO = 10.755× coincides with 2·BPFI = 10.830× (an IR harmonic) within the
   slot tolerance — including it would let an inner-race fault cross-talk into
   the OR detector. (No IR/B examples were provided, so this must be guarded
   by reasoning, not by data.)

2. **OR score = presence test (max), not a weighted mean.** The OR logit is the
   max z over its 4 slots and 5 bands. *Physical argument:* an OR fault is
   declared when **any** characteristic OR frequency stands out above the
   threshold — this is the standard envelope-diagnosis practice (check
   BPFO, 2×BPFO and sidebands). A normalized weighted mean, like v1's IR/B
   rule, would stay below threshold for a small fault that shows only its
   fundamental (here z = 3.34 at BPFO but 0.36 at 2×BPFO → mean ≈ 1.3 < 3.0):
   that is exactly how v1's no-OR behaviour behaves even when a template is
   present. IR and B keep v1's mean rule unchanged.

3. **Head wiring:** OR logit = OR presence score (v1: constant −10). The
   Normal logit is still `TAU = 3.0`, the a-priori 3σ threshold inherited from
   `t2w_base` — I did **not** re-tune it. Inspection of the 6 windows shows the
   healthy noise floor at characteristic frequencies ≤ 0.58 (≥ 5× below 3σ),
   so the 3σ threshold keeps its false-alarm protection while the observed OR
   signature (3.34) exceeds it. If more sensitivity were ever needed, `TAU` in
   `t2w_base` is the single knob; no threshold was chosen by scoring candidates
   on the cases.

4. **Robustness clamp:** if, at very high rpm, a characteristic frequency falls
   above the 600 Hz envelope grid, its slot clamps to the nearest observable
   bin (v1 would have indexed out of range). No effect in the operating range.

Because the IR/B slots and their normalized weights `(1,1,0.5,0.5)` and
`(1,1,0.5)` are untouched, the IR and B logits are **bit-identical to v1 on all
6 windows** (verified numerically), so v1's behaviour on those classes is
preserved by construction.

## 3. Expected result on these 6 cases (and what I actually got)

| case | true | iter1 logits N/IR/B/OR | predicted | margin |
|---|---|---|---|---|
| 0 | OR | 3.00 / 0.686 / 0.75 / **3.343** | **OR** | 3.343 − 3.0 = +0.34 |
| 1 | Normal | **3.0** / 0.185 / 0.061 / 0.456 | Normal | +2.54 |
| 2 | Normal | **3.0** / 0.291 / 0.172 / 0.514 | Normal | +2.49 |
| 3 | Normal | **3.0** / 0.184 / 0.095 / 0.397 | Normal | +2.60 |
| 4 | Normal | **3.0** / 0.242 / 0.191 / 0.462 | Normal | +2.54 |
| 5 | Normal | **3.0** / 0.206 / 0.225 / 0.357 | Normal | +2.64 |

**Expected: 6/6 correct** (balanced accuracy 1.0 on the present classes), i.e.
the outer-race window is finally detected as OR and no healthy window raises a
false alarm. Verified with `test_iter1.py` (per-window and batched forward):
6/6, IR/B logits identical to v1, batched inference consistent, and the network
predicts Normal on pure Gaussian noise at several rpm values (no false alarms,
no crashes across 900–2400 rpm).
