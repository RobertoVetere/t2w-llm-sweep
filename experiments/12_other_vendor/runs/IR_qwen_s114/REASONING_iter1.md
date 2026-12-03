# REASONING — iteration 1

## What I observed

`report_v1.md` says everything: v1 classified all 5 healthy windows correctly but
the 14-mil inner-race window as **Normal** (logits `3.00 / -10.00 / 1.30 / 0.10`),
because the IR logit is hard-wired to a constant. To design the missing detector I
ran v1's own front end (band-pass bank → rectify → pool to a 1500 Hz envelope →
8-phase Fourier module → per-band z-score) on the 6 cases and read the z-scores at
every bearing/shaft frequency (`analyze1.py`):

| window | true | bpfi | bsf | 2bpfi | ftf | 1x | 2x | 3x | 4x | bpfo | 2bpfo | 2bsf | 4bsf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | **IR** | **4.0** | **4.3** | 1.0 | 2.1 | **5.8** | **3.9** | 3.5 | 2.6 | 0.5 | 0.0 | 0.7 | 0.3 |
| 1–5 | Normal | ≤ 0.3 | ≤ 0.1 | ≤ 0.4 | ≤ 0.7 | ≤ 1.3 | ≤ 1.5 | ≤ 0.6 | 3.1–5.1 | ≤ 0.4 | ≤ 0.3 | ≤ 0.5 | ≤ 0.5 |

(1x/2x/3x/4x = shaft harmonics. All values are the max z over a ±(1 % f₀ + 1 Hz)
window, over all five bands.)

Three physical readings:

1. **The IR window shows the classic inner-race envelope signature**: a line at
   **BPFI** (the defect is struck by each ball at the inner-race pass frequency,
   5.415× shaft = 156 Hz here) **plus strong shaft-order lines 1×/2×** (the defect
   is fixed to the inner race and therefore *rotates with the shaft*, passing the
   accelerometer once per revolution — a stationary outer-race defect produces no
   such lines, which is exactly what discriminates IR from OR) **plus a line at
   BSF** (the severity of the impacts on the defect repeats at the ball-spin rate,
   2.357× shaft = 68 Hz here). In window 0 these four lines carry z = 3.7–5.8 in
   the 1000–3000 Hz band and 2.2–4.4 in the 3000–6000 Hz band.
2. **Healthy windows have nothing at BPFI/BSF (z ≤ 0.3)** and only weak 1×/2×
   shaft lines (z ≤ 1.5). The only strong healthy lines are the 4th shaft harmonic
   at ~116 Hz (z up to 5.1, which there numerically coincides with bpfo+ftf) — so
   high shaft harmonics (3×, 4×) are *not* a safe IR indicator by themselves.
3. The fault is **not** seen as B (2×/4×BSF ≤ 0.7, hence v1's B logit 1.30 < TAU)
   or as OR (BPFO ≤ 0.5) — v1's B/OR detectors are not the problem and must stay
   as they are, since there are no B/OR examples to check against.

## What I changed, and why (`iter1.py`)

Only the read-out of the **IR** detector changed; the front end, the B and OR
templates, and the a-priori threshold are byte-identical in construction to v1:

1. **New IR template** (all frequencies from `t2w_base.fault_orders()`; the 1×/2×
   entries are shaft orders, which are universal, not geometry):
   `IR = [BPFI (1.0), 1× shaft (0.5), 2× shaft (0.5), BSF (0.5)]`.
   * BPFI is the defect passage frequency — the primary IR indicator (1.0).
   * 1×/2× shaft (0.5 each): the defect rotates with the shaft; the combination
     "BPFI *and* shaft lines" is the standard envelope discriminator for inner vs
     outer race. Weights < 1 keep an imbalance-like shaft line from dominating the
     IR logit, and 3×/4× shaft are deliberately **excluded** because healthy
     windows already show 4× up to z = 5.1.
   * BSF (0.5): ball-spin modulation of the impacts on the defect. Sub-dominant
     weight so that a *ball* fault (which is BSF-dominated) still scores higher on
     the B template `(2BSF, 4BSF, 0.5·BSF)` than on IR.
   The score is the band-maximum of the weighted sum (weights renormalised to 1),
   and the IR logit = score, exactly mirroring v1's head: `Normal = TAU = 3.0`
   (the a-priori 3-sigma threshold inherited from v1 — no data was involved in it)
   vs fault score, fault wins iff its combined score exceeds 3 z-units.
2. **Robustness of the bin gather for other speeds**: if a template component
   falls outside the 5–600 Hz envelope grid at a given rpm, its slots stay zero
   and the class weights are renormalised over the audible components (v1 would
   in fact crash on empty index sets at extreme rpm). Still a pure formula, no
   data.
3. Nothing else: filter bank, `|·|`, pooling, 8-phase Fourier module, per-band
   z-score, tolerance windows (1 % f₀ + 1 Hz ≈ one Hann main lobe), B template
   `(2BSF, 4BSF, 0.5·BSF)`, OR template `(BPFO, 2BPFO)`, and `TAU = 3.0` are
   unchanged from `t2w_base`.

No fitting of any kind: every weight is a formula of the geometry
(`fault_orders()`), the shaft speed, or an a-priori argument stated above.

## Expected result on the 6 cases

Running `Net` on the cases (verified, `test_iter1.py`):

| win | true | predicted | logits N / IR / B / OR |
|---|---|---|---|
| 0 | IR | **IR** | 3.00 / **4.29** / 1.30 / 0.10 |
| 1 | Normal | Normal | 3.00 / 0.18 / 0.02 / 0.08 |
| 2 | Normal | Normal | 3.00 / 0.34 / 0.10 / 0.27 |
| 3 | Normal | Normal | 3.00 / 0.48 / 0.37 / 0.06 |
| 4 | Normal | Normal | 3.00 / 0.49 / 0.12 / 0.17 |
| 5 | Normal | Normal | 3.00 / 0.48 / 0.09 / 0.34 |

**Expected (and observed) 6/6.** Window 0: IR logit 4.29 > TAU 3.0 by 1.3 z-units
(band 1000–3000: BPFI 3.7 + 0.5·1× 5.8 + 0.5·2× 3.9 + 0.5·BSF 3.0; band
3000–6000 gives 3.76). Healthy windows: the largest IR score is 0.49, i.e. 2.5
z-units below TAU, so no false alarms. The B and OR logits are numerically
identical to v1's reported values on every window, so v1's B/OR/Normal behaviour
is preserved exactly. Sanity checks: white noise at 1000/1730/2500/3300 rpm →
Normal; the network constructs and stays silent (Normal) at 60/120/4000 rpm where
some template components leave the 5–600 Hz grid.
