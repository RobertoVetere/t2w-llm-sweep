# REASONING — iter1

## What I observed
- In v1, `templates()` only defines a **Ball** template, and the `harm` matrix only fills row 1 (B).
  So the IR and OR scores are always exactly 0, and their logits are always 0. Normal is the constant
  `TAU = 3`. **An inner-race (or outer-race) fault can never be predicted, however strong it is.**
  This explains the field error by structure alone. It does not depend on that event's signal (which was not kept).
  It also explains why v1 "never raised a false alarm".
- Healthy windows (`tools/analyse.py`, a separate script): at BPFI, 2×BPFI, BPFI±1×, BPFO, 2×BPFO and 3×BPFO the
  envelope z-score is ≤ 0.5 in every band. The strongest healthy line is **4× shaft (~115 Hz, z ≈ 3–4.8 in
  3–6 kHz)**, so shaft harmonics are the real false-alarm risk.

## What I changed (`iter1.py`, class `Net(rpm)`)
Same pipeline as v1 (filter bank → |·| → envelope → envelope spectrum → z-score per band → slot max →
weighted mean of lines → best band → logits). Changes:
1. **IR template**:
   - BPFI (weight 1.0) and 2×BPFI (0.5).
   - Sidebands BPFI ± 1× shaft (0.25 each). The inner race turns with the shaft, so the defect enters and leaves the
     load zone once per revolution. That amplitude-modulates the impacts at 1×.
2. **OR template**: BPFO, 2×BPFO, 3×BPFO (1 / 1 / 0.5).
   - The outer race is fixed and the defect stays in the load zone, so there is a clean harmonic series with no sidebands.
3. **Ambiguity filter, applied only to the new IR/OR lines**: a line is dropped if its tolerance window
   (same `0.01·f + 1 Hz` as v1) overlaps a shaft harmonic n×fr or a line of another class.
   - Shaft harmonics are present in healthy machines (4× is the largest healthy line here), so they would cause false alarms.
   - A shared line cannot tell two classes apart.
   - With the 6205 geometry this drops 2×BPFI (10.83×, next to 11× and to 3×BPFO = 10.755×), 2×BPFO (7.17× vs 7×) and
     3×BPFO. IR keeps BPFI and BPFI±1×; OR keeps BPFO.
   - The filter is computed from `fault_orders()` and rpm, so it adapts to any geometry.
4. Class weights are normalised to sum 1 within each class (as in v1), so every score is a z-score
   comparable to the same `TAU = 3`. TAU, the B template and B's weights are **unchanged**. B's logit is
   bit-identical to v1 on all 5 windows (checked in `tools/check.py`).

All frequencies come from `t2w_base.fault_orders()`. Nothing was fitted; no case data enters the weights.

## Expected results on these cases
All 5 Normal windows are predicted Normal. Logits N/IR/B/OR:

| # | N | IR | B | OR |
|---|---|---|---|---|
| 0 | 3 | 0.08 | 0.20 | 0.44 |
| 1 | 3 | 0.19 | 0.32 | 0.01 |
| 2 | 3 | 0.12 | 0.17 | 0.16 |
| 3 | 3 | 0.38 | 0.32 | 0.46 |
| 4 | 3 | 0.11 | 0.28 | 0.25 |

The largest fault score is 0.46, far below 3, so there are no new false alarms. Expected: 5/5.

## Fault classes (by reasoning, no data)
- **B**: unchanged.
- **IR**: an inner-race fault now raises the IR score when the weighted z of BPFI and its sidebands passes 3. Examples:
  - BPFI alone at z ≥ 4.5 (weight 1/1.5) is enough.
  - With visible sidebands, a lower peak is enough.
  - Typical IR envelope peaks are far above this.
- **OR**: BPFO at z > 3.
- **Risk**:
  - an IR fault with strong 1× modulation could put energy near BPFI−1× = 4.415×. That is 0.3× away from 2×BSF (4.713×) and outside its slot, so it does not feed B.
  - The OR template is reduced to its fundamental for this geometry, so OR detection relies on one line.
