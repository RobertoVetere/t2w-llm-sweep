# REASONING — iteration 1

## What I observed

From `report_v1.md` and my own replication of v1's feature pipeline on `cases.npz`
(`analyze_iter1.py`, which reuses v1's exact modules so the numbers are the ones v1 sees):

1. **The missed IR window (win 0, rpm 1730) already contains the diagnosis in v1's
   own envelope spectrum.** Per-band z-scores of the envelope spectrum:
   - **BPFI = 5.415 × fr ≈ 156.1 Hz: z = +7.22 (1000–3000 Hz band), +7.68 (3000–6000 Hz),
     +2.04 (6000–10000 Hz)** — a strong, multi-band line.
   - First harmonic **2 × BPFI ≈ 312 Hz: z = +2.22 / +1.79** — elevated, consistent with
     an impact train.
   - 1×-shaft sidebands (BPFI ± fr ≈ 127/185 Hz): z ≤ +0.63 — present but weak.
   - No other fault order is elevated (BSF, 2/4×BSF, BPFO, 2×BPFO all |z| ≤ 0.85).
   v1's report flags "z>3 at BPFI: 100%" — the information was there; the IR logit was
   simply pinned to −10 (template removed), so `Normal = TAU = 3.0` always won.

2. **The 5 healthy windows are clean at every bearing order:** at BPFI, 2×BPFI and the
   sidebands, |z| ≤ 0.31 in all of them (the only z>3 events in healthy data are
   non-specific lines at random frequencies, e.g. band max 4.4–5.1, never at a fault
   order). The bin-specific template selection (vs. scanning) is what makes this safe.

3. **B/OR scores in the IR window stay low** (0.33 / 0.43, ≪ 3), so no class confusion
   is introduced; and in the healthy windows all v1 fault scores are < 0.38 ≪ 3.

## What I changed, and why

**Only one change: add the missing IR detector and wire it to the IR logit.**
Everything else (filter bank, rectification, 1500 Hz envelope, 8-phase Fourier
magnitudes, per-band z-scoring, B and OR templates, TAU) is kept byte-identical to v1,
so Normal/B/OR behaviour is preserved *by construction* (verified: Normal, B and OR
logits are bit-identical to v1 on all 6 windows).

- **IR template = [(1 × BPFI, 1.0), (2 × BPFI, 1.0)]** — the same "fault line + first
  harmonic" rule v1 already uses for the outer race [(1 × BPFO, 1.0), (2 × BPFO, 1.0)].
  Physics: an inner-race defect is hit once per ball pass, at the inner-race-pass
  frequency BPFI (a pure function of the geometry, from `t2w_base.fault_orders()`),
  producing a decaying-resonance impact train; its envelope spectrum shows a line at
  BPFI with decreasing-amplitude harmonics. The harmonic is included to confirm an
  impact signature (a lone line could be a non-fault tone); equal weights because both
  lines come from the same impact event. Score = per-band weighted sum of the
  max-z inside each 1 %-of-frequency + 1 Hz tolerance window, max over bands — the
  exact v1 scoring rule.
- **Why not require the 1×-shaft sidebands (BPFI ± fr)?** Their depth is set by the
  amplitude modulation of the impact train, which depends on the fault position relative
  to the load zone (in this window they are only z ≈ 0.2–0.6, and they would vanish for
  a fault sitting where the load is constant). The line + harmonics are the invariant
  signature; requiring sidebands would risk exactly the miss v1 already made.
- **Why keep TAU = 3.0 for the Normal logit?** It is v1's a-priori threshold: after the
  per-band z-score, healthy line heights are ≈ unit-variance Gaussian, so 3σ is a
  0.13 %-per-line exceedance probability; we inspect only O(1) physically predicted
  lines per class (no all-band scan), so the per-window false-alarm rate stays low. It
  is unit-free and machine/speed independent. v1 ran at this level with zero false
  alarms, and the observed healthy margins (≤ 0.31 at the IR orders vs 3.0) are wide.
- All fault frequencies are computed as `order × rpm/60` with orders from
  `t2w_base.fault_orders()`, so changing the bearing geometry in `t2w_base` or the
  speed passed to `Net(rpm)` automatically re-targets every detector.

## Expected results on the 6 cases (and what I measured)

| win | true   | expected | measured logits N / IR / B / OR | pred |
|-----|--------|----------|----------------------------------|------|
| 0   | IR     | IR       | 3.00 / **7.85** / 0.32 / 0.43   | IR ✓ |
| 1   | Normal | Normal   | 3.00 / 0.33 / 0.09 / 0.34       | Normal ✓ |
| 2   | Normal | Normal   | 3.00 / 0.19 / 0.20 / 0.38       | Normal ✓ |
| 3   | Normal | Normal   | 3.00 / 0.09 / 0.16 / 0.34       | Normal ✓ |
| 4   | Normal | Normal   | 3.00 / 0.19 / 0.23 / 0.13       | Normal ✓ |
| 5   | Normal | Normal   | 3.00 / 0.13 / 0.02 / 0.08       | Normal ✓ |

**Expectation: 6/6** (IR wins by ~4.9 above the Normal threshold; healthy IR scores are
≤ 0.33, a 9× margin below TAU). Verified with `test_iter1.py`: 6/6, and Normal/B/OR
logits identical to v1.

Additional checks (analysis scripts, no weights involved):
- `synth_check.py`: synthetic impact-train signals at BPFO / BPFI / BSF over a noise
  floor → the net predicts OR / IR / B respectively for strong faults, and each
  template's cross-response to the other frequencies is ≈ 0 (at moderate strength
  scores: OR 0.29, IR 0.42, B 0.19 with cross-terms ≤ 0.12), i.e. the new IR detector
  does not steal B or OR decisions.
- Speed locking works as intended: the IR logit of the fault window is 7.85 at the
  correct speed (1730 rpm) and collapses to 0.03 if queried at the wrong speed
  (1800 rpm), because the bin windows are placed at `order × rpm/60`.

## Files

- `iter1.py` — the improved network (`Net(rpm)`, logits in order Normal, IR, B, OR).
- `analyze_iter1.py` — envelope-spectrum inspection of the 6 cases through v1's pipeline.
- `test_iter1.py` — rule check + 6-case verification + B/OR-preservation check.
- `synth_check.py` (+ `patch_amp.py`) — synthetic class-by-class wiring check.
