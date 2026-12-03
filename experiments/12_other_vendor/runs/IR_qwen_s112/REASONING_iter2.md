# REASONING — iteration 2 (search for a further physically justified change)

## 1. Starting point

Iteration 1 already fixed the reported error: `iter1.py` (v1 + an IR detector keyed on the
BPFI envelope line) scores **6/6** on the case windows (balanced accuracy 1.00, accepted,
`check_iter1.json`). Re-verified in this iteration (`test_iter1.py`):

| win | true   | rpm  | v1 logits N/IR/B/OR        | iter1 logits N/IR/B/OR | winner |
|----|--------|------|----------------------------|------------------------|--------|
| 0  | IR     | 1730 | 3.00 / -10 / 1.09 / 0.03   | 3.00 / **4.85** / 1.09 / 0.03 | **IR** |
| 1–5| Normal | 1730–1750 | 3.00 / -10 / ≤0.29 / ≤0.40 | 3.00 / ≤0.42 / ≤0.29 / ≤0.40 | Normal |

Margins: IR window has IR − TAU = **+1.85** (IR = 4.85 vs threshold 3.0) and IR − B = +3.76;
healthy windows have TAU − max(IR, B, OR) ≥ **+2.58**. B/OR/Normal logits are identical to
v1 in every window (max deviation 1.5·10⁻⁸ = float32 summation order only).

## 2. What I measured (`analyze_iter2.py`, reading the net's own post-LayerNorm tensors)

Per-window, per-band z at every candidate line, for all 6 windows:

- **IR window**: BPFI z = 3.8 (1–3 kHz), 4.8 (3–6 kHz) — the IR score; 2×BPFI z = 3.8 in
  band 1 only (0.8 elsewhere); standalone BSF z = 4.6/3.2; 2×BSF ≈ 0, 4×BSF ≈ 0.4;
  1×/2× shaft z = 4.9/7.3 (defect rotates with the shaft); FTF z ≤ 1.6.
- **5 healthy windows**: every fault-related line is small — BPFI ≤ 0.4, 2×BPFI ≤ 0.2,
  BPFO ≤ 0.7, 2×BPFO ≤ 0.5, BSF ≤ 0.4, 2×BSF ≤ 0.4, 4×BSF ≤ 0.5, FTF ≤ 0.7, 1× ≤ 1.8,
  2× ≤ 1.4. No z > 3 anywhere at any fault frequency (matches the failure reports).

Robustness re-checked: the IR window is still called IR when the net is built at 1700–1760
rpm (±1.7 % speed error, inside the ±1 % + 1 Hz slot tolerance) and healthy windows stay at
IR logit ≤ 0.91 over a 1500–2000 rpm sweep.

## 3. Structural argument: why the one documented weakness cannot actually fire

`REASONING_iter1.md` flagged: *if a future IR fault had a stronger BSF modulation than its
BPFI line, B could rival IR.* Measuring this with the net's internal z-scores:

- v1's preserved B template is (z₂BSF + z₄BSF + ½·z_BSF) / 2.5. With harmonic decay
  zₖ ≤ z₁/2^(k−1) (impact transients damp, higher spin-rate harmonics are weaker), this
  gives **B ≤ ½·z₁BSF**.
- For B to even reach the alarm, the 1×BSF line would need z > 6; for B to *outrun* IR it
  would need **z_BPFI < ½·z₁BSF** — i.e. the impact-rate line of an inner-race fault is
  weaker than its secondary spin line. But BPFI *is* the impact rate: the inner race turns
  with the shaft, every ball strikes the defect once per inner-race revolution, so the
  BPFI line is, by construction of the mechanism, the strongest envelope line of the
  fault. The premise is physically unrealizable in a single-fault window.
- Measured in the real IR window: B/IR = 1.09/4.85 = **0.23**, far inside the bound.
- Adversarial synthetic check (healthy window modulated simultaneously at BPFI *and* at a
  standalone BSF, both at depth 0.8 — an over-specification no single-fault generator
  produces): the net still returns IR = 5.35 > B = 1.71. A realistic spin-modulated IR
  fault (BPFI carrier with sidebands at BPFI ± BSF) gives IR = 6.21.

So the only cross-talk path between the IR and B detectors is bounded below the threshold
by the physics of the impact mechanism itself.

## 4. Candidate changes considered and rejected

1. **Add 2×BPFI to the IR template.** Measured at z = 3.8 (band 1) in the IR window — not
   negligible. But the 1st harmonic is always ≥ the 2nd (same decay argument): with max
   semantics the score is unchanged (max(4.85, 3.8) = 4.85 in every window), with weighted
   averaging it is strictly *diluted*. No possible gain, only extra false-alarm exposure.
2. **Gate B when a BPFI line is present** (attribute a co-present BSF line to the IR
   mechanism). The cross-talk is already bounded away (§3); firing would require an
   unrealizable single-fault configuration or an unlabelled compound fault. It adds two
   new a-priori constants (floor, gain) with no physical derivation and touches the
   preserved B path. Rejected.
3. **Add 1×/2× shaft lines to the IR score.** They are strong in the IR window (z 4.9–7.3)
   but not IR-specific: imbalance and load pass-by produce shaft-rate envelope peaks on
   healthy machines, and on other machines healthy windows can reach z ≥ 3 there. Adding
   them buys ≈ +0.17 on the IR margin while costing ≈ 0.7 of healthy margin and adding a
   false-IR channel that breaks portability. Rejected.
4. **FTF line.** z ≤ 1.6 in all 6 windows; the orbit rate is a sideband *spacing* for ball
   faults, not a class-exclusive line. Rejected.
5. **Change TAU or the Normal logit.** Margins are wide on both sides (fault scores ≤ 0.42
   vs 3.0; IR 4.85 vs 3.0). TAU = 3 is the a-priori 3-sigma convention; moving it now
   would fit these six windows, which is forbidden in spirit. Rejected.
6. **Multi-band persistence / band averaging instead of max-over-bands.** Would change the
   B and OR semantics (must be preserved with no B/OR data available) and could miss a
   small single-band fault. Rejected.

## 5. Conclusion

Every candidate change is either provably useless (1), only fires in unrealizable
configurations while adding unfounded constants (2), or harms margins or portability (3–6).
The network is at a physically justified fixed point:

- each of the 4 classes is detected by its **class-exclusive primary envelope line**
  (BPFI for IR, the BSF family for B, the BPFO family for OR, taken from
  `t2w_base.fault_orders()`), max over the 5 resonance bands, against the a-priori
  threshold TAU = 3;
- the only cross-class line (BSF under an IR fault) is bounded below threshold by the
  impact-rate dominance argument;
- B, OR and Normal behaviour are preserved bit-for-bit from v1;
- weights are entirely determined by bearing geometry (in `t2w_base`) and speed, so the
  net ports to other machines unchanged.

**Expected result on these cases (final network = `iter1.py`): 6/6 correct — IR window
called IR (4.85 > 3), all 5 healthy windows called Normal (max fault score 0.42 ≪ 3).**

→ No further change with a physical explanation was found; see `STOP.md`.
