# REASONING — iteration 1 (`iter1.py`)

## What was observed

1. **v1 failure (`report_v1.md`)**: the OR window (7-mil outer-race fault, 1730 rpm)
   got logits `3.00 / 0.21 / 0.12 / -10.00` → Normal. The OR logit is a hard-coded
   constant in v1 (the OR template was removed), so an OR can never win. The 5 healthy
   windows were classified Normal.

2. **Envelope spectra of the 6 cases** (I replicated v1's band-pass → rectify →
   decimate → 8-phase Fourier → per-band z-score pipeline in `analyze.py` and
   reproduced the report's z-values exactly, including v1's logits):
   - **OR window**: in *all five* filter bands the envelope has strong, narrow lines at
     103 Hz = BPFO (z ≈ 8–12), 207 Hz = 2×BPFO (z ≈ 4–7) and 310 Hz = 3×BPFO
     (z ≈ 1.5–6). (BPFO = 3.5848 × 1730/60 = 103.4 Hz.)
   - **Normal windows**: envelope energy sits on shaft orders (29 Hz = 1×shaft,
     59 Hz = 2×, 116 Hz = 4× at 1750 rpm, etc.). At BPFO / 2×BPFO / 3×BPFO the
     z-scores are ≤ 2.24 in every healthy window — i.e. below the alarm threshold
     TAU = 3.
   - Sidebands at BPFO±1×shaft are **weak in the faulty window too** (z ≤ 2.3) and
     reach 1.9 in a healthy window — they carry no discriminative power here.

## Physical interpretation

An outer-race crack is **fixed in the housing frame**. Every rolling element strikes it
once per ball revolution, so the vibration envelope is (approximately) an impulse train
at the **ball-pass frequency outer, BPFO, with decaying harmonics (2×, 3× … BPFO)**.
Because the defect does not rotate with the shaft, the train is *not* amplitude-modulated
by shaft speed — in contrast to the inner race (rotating defect ⇒ BPFI±1×shaft sidebands,
which is exactly v1's IR template) and the ball (spin ⇒ BSF harmonics with sidebands).
This matches the data: harmonics at BPFO are very strong, shaft-sidebands around BPFO
are not. Therefore the OR detector is **harmonic-based, no sidebands**.

## What was changed (and why)

`iter1.py` is v1's `HandNet` renamed to `Net`, with **two** changes, both from
`t2w_base.fault_orders()` (nothing hard-coded):

1. **OR template restored in the slot selector**
   ```
   OR:  BPFO (w=1.0), 2×BPFO (w=1.0), 3×BPFO (w=0.5)
   ```
   - Frequencies `o["bpfo"] × rpm/60` etc. from `t2w_base.fault_orders()`, so a new
     geometry/speed is picked up automatically; slot = all 1 Hz grid bins within
     `0.01·f0 + 1 Hz` of the target (same tolerance as v1 ⇒ robust to small rpm drift).
   - Weights 1.0 / 1.0 / 0.5 follow v1's convention (fundamental and first strong
     harmonic = 1.0, weaker lines = 0.5) and the observed decay of impact harmonics
     (2×BPFO strong, 3×BPFO weaker). Weights are normalised by their sum, as in v1.
   - **No sidebands** (physical argument above; sidebands observed below threshold).
2. **Head wiring**: the 4th logit is now the OR score (identity routing like IR/B),
   instead of v1's constant −10. The Normal logit stays the a-priori threshold
   TAU = 3.0 (z-score at which a line in a band is declared anomalous; fixed, not fitted).

Everything else — filter bank, rectification, 1500 Hz envelope rate, 8-phase Fourier
modules, per-band z-score, IR and B slot groups and weights, TAU — is **byte-for-byte
the same design as v1**. The IR and B slot sub-matrices of the gather/harm layers are
unchanged (only an extra OR group is appended), so on any signal the Normal, IR and B
logits are numerically identical to v1's. No weights were fitted to the cases: all of
them are windowed-sinc / cosine-basis / one-hot / template formulas, and the only
threshold is v1's pre-existing TAU = 3.

## Expected result on these cases (and what I actually measured)

| case | true | expected | measured logits N/IR/B/OR | verdict |
|---|---|---|---|---|
| 0 | OR | OR (score ≈ 7.4 ≫ 3) | 3.00 / 0.21 / 0.12 / **7.35** | OK |
| 1 | Normal | Normal (all scores ≪ 3) | 3.00 / 0.07 / 0.13 / 0.14 | OK |
| 2 | Normal | Normal | 3.00 / 0.12 / 0.18 / 0.25 | OK |
| 3 | Normal | Normal | 3.00 / 0.13 / 0.33 / 0.15 | OK |
| 4 | Normal | Normal | 3.00 / 0.17 / 0.30 / 0.27 | OK |
| 5 | Normal | Normal | 3.00 / 0.24 / 0.07 / 0.27 | OK |

**6/6 correct, balanced accuracy 1.0.**

Margins: the OR window scores 7.35 (≈ 2.4× above TAU), the worst healthy window scores
≤ 0.33 in any fault channel (≈ 9× below TAU) — no false alarms, same "silent when
healthy" behaviour as v1. The per-window OR score at the true rpm is the max over bands
of the weighted (z_BPFO + z_2BPFO + ½ z_3BPFO); in the OR window several bands give
≥ 6, while in healthy windows the same combination stays < 1.4 (cross-band max upper
bound). IR/B behaviour on unseen classes is preserved exactly (Normal/IR/B logits
bit-identical to v1 on all 6 cases, checked in `test_iter1.py`).

Robustness note: with the 1%+1 Hz slot tolerance, the 1730-rpm OR window is still
detected by nets built at 1740–1772 rpm (score 5.2–7.4) and degrades only beyond ~2.7%
rpm error (1797 rpm) — consistent with the tolerance by construction.

## Files

- `iter1.py` — the network (class `Net(rpm)`, `forward(x: (B,1,24000)) -> (B,4)`).
- `analyze.py` — envelope-spectrum inspection used above (allowed; separate script).
- `test_iter1.py` — 6-case evaluation + v1-preservation + rpm-tracking checks.
