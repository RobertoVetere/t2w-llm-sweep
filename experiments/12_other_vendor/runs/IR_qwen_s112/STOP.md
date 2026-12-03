# STOP — no further physically justified change exists (iteration 2)

## State

The reported error (inner-race fault window not classified as IR) was fixed in iteration 1.
The final network is `iter1.py` = v1 (`t2w_base.HandNet`) plus an IR detector whose template
is the fundamental BPFI envelope line (weight 1.0), scored exactly like v1's B and OR
detectors (slot around `mult × shaft frequency` with ±1 % + 1 Hz tolerance, max over the 5
resonance bands) and compared against the a-priori threshold TAU = 3 (Normal logit).
Measured on the 6 case windows: **6/6 correct** (IR window: logits N/IR/B/OR = 3.00/4.85/1.09/
0.03; healthy windows: max fault logit 0.42). B, OR and Normal logits are bit-identical to v1.

## Why stop: the candidate space is exhausted with physical arguments

1. **BPFI is the class-exclusive signature of an inner-race fault.** The inner race rotates
   with the shaft, so every ball strikes the defect once per inner-race revolution; the
   impact-rate line is BPFI and it is the strongest envelope line of the fault by
   construction of the impact mechanism. No other fault type (ball, outer race) produces a
   line at BPFI, so a BPFI-line detector at the a-priori 3-sigma threshold is already the
   physically optimal IR test. In this case the 1st harmonic is z = 3.8/4.8 in the two
   resonance bands, 62 % above threshold, robust to ±1.7 % speed error.
2. **Adding the 2nd BPFI harmonic cannot help.** Measured at z = 3.8 in one band of the IR
   window, but harmonic amplitudes decay with order, so the 1st line is always ≥ the 2nd:
   a max-semantics addition is a no-op in every window and a weighted addition strictly
   dilutes the score. It would only add false-alarm surface.
3. **The one cross-talk path (BSF line co-present under an IR fault) is bounded below
   threshold by physics.** v1's preserved B template is (z₂BSF + z₄BSF + ½·z_BSF)/2.5, which
   with harmonic decay is ≤ ½·z₁BSF. For B to outrun IR the impact-rate line of an
   inner-race fault would have to be more than twice weaker than its secondary spin line —
   unrealizable in a single-fault window. Measured ratio in the real IR window: B/IR = 0.23.
   An adversarial synthetic (simultaneous BPFI and standalone BSF modulation, depth 0.8 each)
   still yields IR = 5.35 > B = 1.71. A gating rule "suppress B when BPFI is present" would
   therefore only fire in unrealizable or unlabelled compound-fault configurations, would add
   two constants with no physical derivation, and would touch the preserved B path.
4. **Shaft-rate (1×/2×) support was rejected for portability.** Strong in the IR window
   (z = 4.9–7.3) but produced by imbalance/load pass-by on healthy machines; healthy windows
   on *other* machines can reach z ≥ 3 at shaft rate, which would create a false-IR channel
   in exchange for ≈ +0.17 of IR margin. FTF is a sideband *spacing* for ball faults (z ≤ 1.6
   here), not a detector line.
5. **The threshold must not move.** Margins are already wide on both sides (fault scores
   ≤ 0.42 vs TAU = 3 on healthy; 4.85 vs 3 on the fault). TAU = 3 is the a-priori 3-sigma
   convention of the envelope method; changing it against these six windows would be fitting.
6. **Any change to band pooling (multi-band persistence, band averaging) would alter the B
   and OR semantics**, which must be preserved since this batch contains no B or OR examples
   — and could miss small single-band faults.

## Verification performed this iteration (`analyze_iter2.py`, `test_iter1.py`, `rule_check.py`)

- Per-window, per-band z at all candidate lines for all 6 windows, read from the net's own
  post-LayerNorm tensors: healthy windows show ≤ 1.8 at every fault-related line.
- Preservation: B/OR/Normal logits of `iter1.py` identical to v1 on all 6 windows
  (max deviation 1.5·10⁻⁸, float32 summation order).
- Speed robustness: IR window still IR at build rpm 1700–1760; worst healthy IR logit over a
  1500–2000 rpm sweep is 0.91 < 3.
- Synthetic single-fault sanity: BPFI → IR (6.2), BPFO → OR (3.6), 2×BSF → B (3.3 at depth 1,
  v1's own preserved threshold behaviour), 2×shaft → Normal.
- Compliance: no forbidden tokens in `iter1.py`; all fault orders come from
  `t2w_base.fault_orders()` (verified by monkey-patching the geometry: the IR slot moves to
  the new BPFI); no weights depend on the case data.

## Expected result on these cases (final network = `iter1.py`)

6/6 correct: the IR fault window is classified IR (4.85 > 3.0, margin +1.85); the 5 healthy
windows are classified Normal (max fault logit 0.42, margin ≥ 2.58). No false alarms, no
regression; B and OR behaviour unchanged from v1.
