# REASONING — iteration 1 (restoring the IR detector)

## What I did first

I replicated the v1 pipeline (bandpass bank → full-wave rectification → decimate to 1500 Hz
→ 8-phase Hann-windowed Fourier of the envelope → per-band LayerNorm z-scores → bin slots)
in numpy with a separate script (`analysis1.py`, `analysis2.py`, `debug*.py`) and validated it
bit-for-bit against the real network: v1's logits on all 6 windows reproduce `report_v1.md`
exactly (e.g. w0: B = 1.146, OR = 0.382). All numbers below are the *true* in-network z-values
(extracted from the network's own layers, `table_true.py`).

One subtlety found during this: v1's `LayerNorm` uses the default `eps = 1e-5`, so
z = (m − μ)/√(σ² + eps). The eps term is an **absolute amplitude floor**: in quiet passbands
(envelope-spectrum σ < √eps ≈ 3.2e-3, i.e. here bands 6k–22k) a line can never reach a large z
unless it is strong in absolute terms; in energetic bands it reduces to the usual σ rule.
This is v1's design; I keep it untouched.

## What I observed

**IR case (w0, 14 mil, 1750 rpm, shaft = 29.167 Hz):**

| line (order × shaft) | f0 (Hz) | band0 1–3k | band1 3–6k | band2 | band3 | band4 |
|---|---|---|---|---|---|---|
| BPFI (5.4152) | 157.94 | **3.58** | **3.59** | 0.62 | 0.09 | 0.08 |
| 2×BPFI (10.8304) | 315.89 | 1.00 | 0.83 | 0.32 | 0.05 | 0.03 |
| BPFI − 1×shaft (4.4152) | 128.78 | **3.24** | 1.12 | 0.21 | 0.00 | 0.00 |
| BSF (2.3567) | 68.74 | 4.67 | 3.81 | 0.30 | 0.06 | 0.06 |

- The impact line BPFI is present in **two passbands simultaneously** (z ≈ 3.6 in 1–3k and
  3–6k Hz) — the impact excites a wideband structural resonance, as expected for a 14-mil fault.
- The first lower shaft sideband BPFI − 1×shaft (defect orbits with the shaft → impacts
  amplitude-modulated at 1×shaft) is also clearly present (z = 3.24).
- There is additionally strong energy in the **BSF slot** (z ≈ 4.7/3.8). Physically this is not
  a ball signature of an IR fault; the 3rd lower sideband BPFI − 3×shaft = 70.4 Hz falls inside
  the BSF slot's ±(1% + 1 Hz) window. I therefore **deliberately did not** add the BSF slot to
  the IR template: it is the ball class's diagnostic line, and there are no ball examples to
  verify cross-talk against — the class separation has to be preserved by reasoning.
- The strong 1×/2×shaft envelope peaks seen in the report (z ≈ 6.2/4.2) are *not* used either:
  shaft harmonics are also large in every healthy window (machine-specific, not bearing-specific).

**Healthy windows (w1–w5, 1730/1750 rpm):** every fault-order line — BPFO, 2BPFO, BPFI, 2BPFI,
BPFI−1×shaft, BSF, 2BSF, 4BSF, FTF, 1×/2×shaft — stays at **z ≤ 0.32** (single band, w2 at
BPFI/1–3k), and ≤ 0.12 after requiring two passbands. No healthy window shows any line above
1.0 in two bands at once. (An ε-free hand analysis had suggested a lone 160–163 Hz cluster
reaching z ≈ 3 in w5's quiet 16–22k band; in the real network that band is muted by the eps
floor — true z = 0.02 — and the 2-band rule below would reject such a single-band spike
anyway.)

## What I changed in `iter1.py` (class `Net`)

1. **Restored the IR template**, all lines taken from `t2w_base.fault_orders()` × shaft
   frequency (nothing hard-coded): `{BPFI, 2×BPFI, BPFI − 1×shaft}` — the impact line, its
   harmonic, and the first lower sideband (a comb signature that only the rotating inner
   race produces; an outer-race defect, being stationary, has no shaft sidebands).
2. **IR score = max over the 3 lines of the 2nd-highest z across the 5 passbands**
   (2-passband corroboration). Physical argument: a bearing impact excites a wideband
   resonance, so a genuine line must appear in at least two passbands; a lone single-band
   spike at a fault frequency is a band-specific tone and must not alarm. This is the
   rule that makes the detector robust when it is later moved to other machines with
   unknown healthy spectra. Implementation uses only fixed ±1 weights:
   x_(2) = max_{i<j} min(x_i, x_j) and min(a,b) = a − ReLU(a−b).
3. **B and OR detectors are bit-identical to v1** (same lines, same [0.4, 0.4, 0.2] and
   [0.5, 0.5] line weights, same ±(1% + 1 Hz) slots, weighted sum then max over passbands) —
   there are no ball/outer-race examples in these cases, so their behaviour is preserved
   by construction, not by inspection.
4. **Head:** the Normal logit stays `TAU = 3.0` (v1's a-priori 3-sigma rule, unchanged —
   this is what guarantees "no false alarm" on healthy data, whose line scores are ≤ 0.32),
   and the IR logit now passes the IR score through (it was the constant −10). A fault
   class wins iff its score exceeds TAU, exactly as for B/OR in v1.
5. Everything else (filter bank, rectification, decimation, Fourier matrix, LayerNorm,
   slot tolerance) is v1's, unchanged. No parameter was fitted to the cases: the only
   judgment choices are structural (which comb lines, 2-band corroboration) and are
   physical, stated above.

## Expected result on these 6 cases

| # | true | IR score | B | OR | Normal (TAU) | prediction |
|---|---|---|---|---|---|---|
| 0 | IR | **3.58** | 1.15 | 0.38 | 3.00 | **IR** (margin 0.58) |
| 1 | Normal | 0.07 | 0.15 | 0.24 | 3.00 | Normal (margin 2.68) |
| 2 | Normal | 0.11 | 0.07 | 0.32 | 3.00 | Normal |
| 3 | Normal | 0.07 | 0.18 | 0.26 | 3.00 | Normal |
| 4 | Normal | 0.09 | 0.31 | 0.09 | 3.00 | Normal |
| 5 | Normal | 0.11 | 0.13 | 0.15 | 3.00 | Normal |

Expectation: **6/6 correct** (balanced accuracy 1.0), and the network's B/OR outputs are
unchanged from v1 on every window.

## Checks performed

- `test_iter1.py`: per-window `Net(rpm)`, single `Net(1750)` over all windows, single
  `Net(1730)` over all windows, and a batched `(6, 1, 24000) → (6, 4)` forward — all 6/6.
- v1 parity: B and OR logits of `iter1.Net` equal v1 `HandNet` logits on all 6 windows.
- `_SecondHighestK` against numpy order-statistics: max abs error 1.5e-7 (float32).
- Speed sweep on the fault window: the IR score locks only at the true speed
  (3.58 at 1750 rpm; ≤ 1.24 within ±50 rpm, because the slot tolerance is ±(1% + 1 Hz) —
  the detector assumes `rpm` is supplied, as in v1).
- `iter1.py` contains none of the forbidden constructs; all weights are the ±1/normalized
  constants and closed-form filters documented next to them in the code.

## Known limits (honest)

- The fault margin is modest (3.58 vs 3.0): the 14-mil fault is well visible, but a much
  smaller IR fault that never puts a line at z > 3 in two bands would be missed. This is
  the conservative side of the trade-off: the 2-band rule plus the a-priori 3σ threshold
  minimise false alarms on unseen machines, which is the property v1 was built around.
- At very low rpm (< ~250) the 4th-harmonic BSF slot approaches the BPFI−1×shaft slot
  (orders 4.713 vs 4.415); the ±(1% + 1 Hz) windows stop overlapping above ~580 rpm. This
  proximity already exists between lines in v1's templates and does not affect this machine
  (1730–1750 rpm).
