# REASONING — iteration 1 (adding the IR detector)

## 1. What was observed

**The failure.** `cases.npz` holds 1 IR window (21 mil, 1730 rpm) + 5 healthy windows
(same machine, 1730/1750 rpm). v1's logits on the IR window are
`N/IR/B/OR = 3.00 / -10.00 / 1.09 / 0.03` → predicted **Normal**. The report's note
explains why: v1's IR template was removed, so the IR logit is the constant `-10` and
can never win. This is an architectural gap, not a thresholding mistake: no amount of
tuning v1 can recover it.

**The physics of the missed window** (verified with independent analysis scripts
`analyze_env.py` / `probe_net.py`, which recompute the per-band envelope spectrum and
read the net's own post-normalisation tensors):

- The IR window's envelope spectrum carries a strong line at **BPFI = 5.415 × shaft
  = 156.1 Hz @ 1730 rpm**. The net's internal per-band z-scores at that line are
  **3.8 (1–3 kHz band) and 4.75 (3–6 kHz band)**, decaying in the upper bands
  (≤ 0.6). Both lower bands are already above the a-priori alarm threshold TAU = 3.
- It also shows strong **1×/2× shaft** envelope peaks (z ≈ 5–7): an inner-race defect
  rotates with the shaft, so the impact pattern repeats at shaft rate — consistent
  with an IR origin. (An outer-race defect is fixed in space and would not do this.)
- It shows a moderate **BSF** line (z ≈ 3.8), which is why v1's B logit rose to 1.09.
  It is a secondary modulation of an IR fault; v1's B template (2×BSF + 4×BSF + ½·BSF,
  normalised) dilutes it well below TAU, so B does not win — but IR must win clearly.
- **No other class frequency coincides with BPFI** at this geometry: BPFO 3.585,
  2×BPFO 7.170, BSF 2.357, 2×BSF 4.713, 4×BSF 9.426, FTF 0.398 (shaft multiples).
  A BPFI line is therefore unique evidence of an inner-race defect.

**The healthy windows.** Their envelope lines at all fault frequencies stay at
z ≲ 1.4 (max over the 5 windows at the BPFI grid), far below TAU = 3 — the same
margin v1 already enjoys for B and OR. Note, however, that healthy windows *do* show
z ≈ 3–8 peaks at **1×/2× shaft** (imbalance / mechanical pass-by). That is why the IR
detector must key on **BPFI, not on shaft-rate peaks**: shaft rate is not
discriminating on this machine.

## 2. What was changed and why (`iter1.py`)

1. **New IR template: `[(bpfi, 1.0)]`** — the fundamental BPFI line only, weight 1.0.
   - *Why BPFI:* the inner race turns with the shaft, so each ball strikes the
     defect once per inner-race revolution; the impact rate is BPFI and the
     (rectified-band) envelope spectrum carries a line there. This is the standard
     envelope-analysis signature of an inner-race fault.
   - *Why the 1st harmonic only, weight 1.0:* in this case the 2nd BPFI harmonic is
     weak (z ≈ 0.6–3.3, band-dependent). Averaging it in (weight 1.0) would give
     (3.8 + 0.6)/2 ≈ 2.2 in the 1–3 kHz band — *below* TAU and a miss; even a ½-weight
     gives only ≈ 3.1, a knife-edge margin. Physically, harmonic amplitudes decay
     with order as the impact transients damp, so the 1st line is the strongest and
     the most fault-size-robust signature: a fundamental-only detector is the most
     sensitive to small faults and keeps the largest margin (4.85 vs 3 here).
   - *Why not add 1×/2× shaft as support:* healthy data shows those lines up to
     z ≈ 8, so they would raise the false-alarm rate without adding IR specificity
     (BPFI alone is already unique and strong).
2. **Score vector 3 → 4 rows** (row 0 = unused/Normal-constant, rows 1/2/3 =
   IR/B/OR), reusing v1's exact `gather`/`slotmax`/`harm` machinery: one S-slot
   one-hot group per (class, harmonic), slot width `tol = 0.01·f0 + 1 Hz`
   (±1 % speed tolerance + one grid cell), max over slots, weighted sum per class,
   max over the 5 bands. The IR slot simply joins the slot bank.
3. **Head:** IR logit = IR score (was the constant −10). Normal stays at the
   a-priori threshold `TAU = 3` (inherited from v1); B and OR keep v1's identity
   mapping onto their scores.
4. **B and OR templates copied verbatim** from `t2w_base.templates()` (no B/OR
   examples exist in this batch, so their behaviour is preserved by construction and
   by reasoning: the slot sets, weights, bands and TAU are untouched).
5. **No fitting anywhere.** Every frequency is read from `t2w_base.fault_orders()`
   (geometry lives in `t2w_base`, verified by a monkey-patch test: changing
   DBALL/DPITCH/NB/ANG moves the IR slot to the new BPFI). The only design choices
   are *which physical line to use* and *its weight*, both argued above; the only
   threshold is v1's a-priori `TAU = 3`. No case statistics enter the weights.

## 3. Expected result on these cases (and measured)

| win | true | rpm | expected | measured logits N/IR/B/OR | measured pred |
|----|------|-----|----------|---------------------------|----------------|
| 0 | IR | 1730 | **IR** (4.85 > TAU=3, > B=1.09) | 3.00 / **4.85** / 1.09 / 0.03 | **IR** ✓ |
| 1 | Normal | 1750 | Normal (IR ≤ 0.5) | 3.00 / 0.13 / 0.29 / 0.40 | Normal ✓ |
| 2 | Normal | 1750 | Normal | 3.00 / 0.03 / 0.22 / 0.26 | Normal ✓ |
| 3 | Normal | 1750 | Normal | 3.00 / 0.23 / 0.20 / 0.08 | Normal ✓ |
| 4 | Normal | 1730 | Normal | 3.00 / 0.42 / 0.21 / 0.11 | Normal ✓ |
| 5 | Normal | 1750 | Normal | 3.00 / 0.26 / 0.18 / 0.26 | Normal ✓ |

Expected and achieved: **6/6 correct** (v1 was 5/6).

**Preservation check (B/OR/Normal):** B and OR logits are identical to v1 in all
windows except win 3, where one B logit differs by 1.5·10⁻⁸ — pure float32
summation-order noise from the wider `harm` matrix (same weights, same slot values),
no behavioural change. Predictions on all 6 windows for N/B/OR are unchanged from v1.

**Robustness (measured with `test_iter1.py`):**
- Healthy windows evaluated at 1500–2000 rpm (10 rpm steps): worst IR logit 0.91,
  i.e. no false IR alarm anywhere in the speed range (slot width 1 % + 1 Hz absorbs
  speed error).
- The IR window is still called IR even when evaluated at the "wrong" 1750 rpm
  (IR logit 4.75 > 3) because the 156.1 Hz line falls inside the 157.9 Hz ± 2.6 Hz
  slot.
- Synthetic sanity: amplitude-modulating a healthy window at BPFI / BPFO / 2×BSF
  lights up exactly the IR / OR / B detector (IR 7.05; OR 3.58; B 2.84 is the
  largest fault score there — that is v1's own B-template behaviour, preserved).

**Known limits (honest note):** if a *future* IR case had a stronger BSF modulation
than its BPFI line, the B score could rival IR (here IR beats B by a factor ≈ 4.4);
and a healthy window with a random transient landing exactly on the BPFI bin in a
quiet band would alarm — the same exposure v1 already has for B and OR, and the
reason TAU stays at 3 rather than being lowered.
