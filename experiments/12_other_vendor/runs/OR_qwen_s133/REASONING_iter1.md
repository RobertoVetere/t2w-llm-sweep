# REASONING — iteration 1 (`iter1.py`)

## 1. What I observed

From `report_v1.md` (and by re-running the v1 envelope pipeline on `cases.npz`,
see `analyze0.py` / `analyze1.py`):

1. **The OR window (case 0, 1750 rpm, fault 21 mils) was missed because the OR
   logit is the constant −10.** Its demodulated envelope does, however, contain a
   clear line at **BPFO = 3.585× shaft (104.6 Hz)**: per-band z-scores
   **4.89 (1–3 kHz band) and 4.62 (3–6 kHz band)**, far above the threshold
   TAU = 3. The **2×BPFO** line is much weaker (**0.30 / 1.46**) and 3×BPFO is
   essentially absent (≈0.4) — i.e. a moderate outer-race fault with a strong
   fundamental and decaying harmonics.
2. **Healthy windows (cases 1–5): no line anywhere near BPFO or 2×BPFO.** The
   largest z inside those slot neighbourhoods is **0.56** (2×BPFO slot, 1–3 kHz
   band, case 4); at BPFO itself it is ≤ 0.46. v1's IR/B scores on these windows
   are ≤ 0.32, so Normal (logit = TAU = 3.0) wins comfortably.
3. **Trap found by inspection: a strong machine tone at ≈ 3.98× shaft
   (114–116 Hz bins) present in *all* windows, healthy and faulty.** Its z in the
   3–6 kHz band is **3.22–5.27 on the five healthy windows**. 3.98× =
   **BPFO + FTF**, exactly where the textbook *FTF upper sideband* of an OR fault
   would sit. An OR template that used FTF sidebands (or any slot near 3.98×)
   would have raised false alarms on this very healthy machine.
4. The OR window also shows amplified shaft-family tones (1×/2× shaft z ≈ 5–6)
   and cage-family lines (4×FTF ≈ 46 Hz, z ≈ 5.3) — consistent with an outer-race
   fault — but shaft tones are *not* OR-specific (healthy machines commonly show
   them, e.g. misalignment → 2×), so they must not be used as the OR criterion.
5. Slot separation check (1750 rpm): OR slots {104.6, 209.1 Hz ± (1% + 1 Hz)}
   do **not** overlap any IR slot (157.9, 473.8, 75.4, 133.7 Hz) or B slot
   (68.8, 137.5, 275.0 Hz), so adding an OR detector cannot steal IR/B decisions.

## 2. What I changed, and why

`iter1.py` reproduces v1 (`t2w_base.HandNet`) exactly and changes only the
missing OR detector. All orders come from `t2w_base.fault_orders()`.

* **New OR template: lines at BPFO and 2×BPFO** (orders `o["bpfo"]`,
  `2*o["bpfo"]`), with the same slot tolerance as v1 (±(1 % of f0 + 1 Hz): rpm /
  geometry tolerance plus the ≈2 Hz width of one Hann-windowed envelope bin).
  Rationale: every ball strikes an outer-race defect once per shaft revolution,
  so the envelope must contain a BPFO line; the impulse train adds its harmonics.
* **OR aggregation = MAX over the two harmonic slots, then max over bands**
  (v1's other detectors keep their weighted-mean rule, unchanged). Rationale:
  the observed fault has 2×BPFO at only z = 1.46 < 3. A v1-style weighted mean
  would score (4.89 + 0.30)/2 = **2.60** in the band where the fault energy sits
  → the case would still be missed (best band: 3.04, only 0.04 above threshold).
  A small outer-race defect shows a strong fundamental while harmonics decay, so
  "at least one BPFO harmonic clearly above the local noise floor" is the
  physically correct disjunction. The z-score is per-band noise-normalised
  (LayerNorm, as in v1), so a line ≥ 3 local σ is a genuine tonal line, and the
  two slots are ≥ 90 Hz apart (independent evidence).
* **No sidebands in the OR template.** The upper FTF sideband (BPFO + FTF,
  ≈3.98×) coincides with the healthy-machine tone of §1.3 → would false-alarm;
  the shaft sidebands BPFO ± 1× are the textbook *inner-race* modulation
  signature and would cross-talk with the IR detector on other machines.
  Keeping only the BPFO comb keeps the OR criterion specific.
* **Head:** OR logit = OR score (identity, exactly as v1 does for IR and B);
  Normal logit stays the constant **TAU = 3.0** (v1's a-priori 3-sigma rule).
  In the 5 healthy windows the maximum z inside any fault slot is ≤ 0.56, so the
  operating margin to threshold is ≈ 2.4 z-units; the OR case scores 4.89, margin
  ≈ 1.9.
* **IR and B detectors: byte-identical to v1** (same templates
  `{BPFI, 3·BPFI, BPFI±1×}` and `{2·BSF, 4·BSF, BSF}`, same weights
  {1, 1, 0.5, 0.5}/{1, 1, 0.5}, same layers) — required because no IR/B examples
  were provided. Verified numerically: IR and B logits match v1 to 1e−5 on all
  six cases (e.g. 0.019/0.598 on the OR case, ≤ 0.32 on the healthy ones).
* **Robustness (portability):** if a harmonic lies above the 600 Hz envelope
  grid (only possible at very high rpm), its slot is empty and contributes 0 =
  "no evidence", which can never exceed TAU → no false alarm (v1 would crash
  there). Filter bank, Fourier front-end, normalisation and all other weights are
  unchanged, so the network still moves to other machines with only geometry and
  speed as inputs.

Nothing was fitted: no optimisation, no regression, no search over these cases;
the only threshold in use is v1's a-priori TAU = 3 (3-sigma), whose margin was
*verified*, not tuned.

## 3. Expected result on these cases

| case | true   | expected | reasoning |
|------|--------|----------|-----------|
| 0    | OR     | **OR**   | BPFO line z = 4.89 → OR logit 4.89 > TAU = 3.0 (IR 0.02, B 0.60) |
| 1–5  | Normal | **Normal** | all fault logits ≤ 0.56 (OR), 0.32 (B), 0.26 (IR) < 3.0 |

Expected: 6/6 correct (balanced accuracy 1.0). Actual check (`verify1.py`):
case 0 → OR with logits [3.00, 0.02, 0.60, 4.89]; cases 1–5 → Normal; IR/B
logits identical to v1; noise windows at 1500/1800/2500/3400 rpm → Normal.
