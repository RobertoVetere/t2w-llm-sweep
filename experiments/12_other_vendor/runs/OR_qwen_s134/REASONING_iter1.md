# REASONING — iteration 1 (adding the outer-race detector)

## What I observed

**From `report_v1.md` and by re-running v1 on the 6 cases (`analyze.py`):**

* The failed window (0, OR fault, 7 mils, 1750 rpm) has a textbook outer-race
  envelope signature. In the per-band z-scored envelope spectra:
  * a strong tone at **BPFO ≈ 104.6 Hz** (3.585 × 29.17 Hz): z = **10.1** in the
    1000–3000 Hz band (also 7.5 in 3000–6000 Hz);
  * its **2nd harmonic 2×BPFO ≈ 209 Hz**: z = **5.1** (1000–3000 Hz band);
  * a 3rd harmonic (3×BPFO ≈ 314 Hz) is weak (z ≈ 0.9) — harmonics of the
    contact impact decay with order, so the fundamental dominates;
  * an **FTF (11.6 Hz) modulation** z ≈ 5.3 (cage passing the defect) — a cage
    indicator, not part of the 4-class output;
  * all **IR-family lines are quiet** (BPFI z ≤ 0.11, 3×BPFI z ≤ 0.01,
    BPFI±1×shaft z ≤ 1.6) and all **ball lines quiet** (BSF z ≤ 0.47, 2×/4×BSF
    z ≤ 0.05).
  v1 had no OR template (its OR logit was hard-wired to −10), so it output
  Normal (logit 3.0) with IR = 0.79, B = 0.27.
* The 5 healthy windows show a benign **4×shaft tone at 114–116 Hz** (z ≈ 3.8–4.7
  in the 3000–6000 Hz band — the "z > 3 in some band" of the report). Crucially it
  is **not on any bearing order**: it sits ~11 Hz away from BPFO (104.6 Hz) and
  ~42 Hz from BPFI (157.9 Hz), far outside the slot tolerance (0.01·f₀ + 1 Hz ≈
  2 Hz). On the bearing-specific lines the healthy windows give
  z(BPFO) ≤ 0.34 and z(2×BPFO) ≤ 0.43 — i.e. an order-of-magnitude gap between
  healthy (≤ 0.5) and faulty (≥ 5.1) on the OR lines.

## What I changed and why

`iter1.py` is `t2w_base.HandNet` with **exactly two changes**; every other weight
is bit-identical (verified: IR and B logits come out to 1e-5 on all 6 cases), so
the IR and B detectors keep their v1 behaviour on unseen faults.

1. **`templates()` gains the OR entry `(bpfo, 1.0), (2*bpfo, 0.5)`**, with the
   orders taken from `t2w_base.fault_orders()` (geometry can still be changed
   later). Physical arguments, written as comments in the code:
   * the outer race is **stationary**, so the defect is struck by every ball at the
     constant rate BPFO = (N/2)(1−r)·fr → the envelope shows tones at BPFO and its
     harmonics, **without the ±1×shaft sidebands** that mark a *rotating* (inner)
     ring. Omitting sidebands is precisely what separates OR from IR;
   * the **1st harmonic is the strongest/most reliable line** (contact-impact
     harmonics decay with order), hence weight 1.0; the 2nd harmonic confirms and
     gets 0.5;
   * **3×BPFO is deliberately skipped**: 3·bpfo = 10.75 shaft orders sits on top of
     2·bpfi = 10.83 (inner-race family) and would cross-excite both detectors;
     2·bpfo = 7.17 orders is clear of every other characteristic order.
2. **`head`: the OR logit is now the OR score** (weighted mean of the in-slot
   z-scores of BPFO/2×BPFO, max over the 5 bands), instead of the constant −10.
   The Normal logit remains the a-priori threshold **TAU = 3.0**: a fault is
   declared only when its envelope z-score exceeds 3 in some band. Healthy spectra
   put z ≤ ~1 on bearing-specific lines, any contact fault puts z ≳ 5 there, so
   3 sits between the two regimes and preserves v1's no-false-alarm property.

No data were used to set any weight or threshold: the templates come from bearing
physics (orders from `fault_orders()`), the slot tolerance (0.01·f₀ + 1 Hz) covers
the Hann main lobe of the ~2 Hz-resolution envelope spectrum plus 1 % speed drift,
and TAU = 3 is v1's original a-priori value, here validated by the observed healthy
(≤ 0.5) vs faulty (≥ 5.1) separation on the OR lines.

## Expected result on these cases (and what I measured)

| window | true | expected | measured logits N/IR/B/OR |
|---|---|---|---|
| 0 | OR | **OR** (score 0.67·10.1 + 0.33·5.1 ≈ 8.4 > 3) | 3.00 / 0.79 / 0.27 / **8.41** |
| 1 | Normal | **Normal** (max fault score ≈ 0.37 < 3) | 3.00 / 0.24 / 0.07 / 0.37 |
| 2 | Normal | **Normal** | 3.00 / 0.24 / 0.24 / 0.20 |
| 3 | Normal | **Normal** | 3.00 / 0.05 / 0.20 / 0.26 |
| 4 | Normal | **Normal** | 3.00 / 0.08 / 0.28 / 0.24 |
| 5 | Normal | **Normal** | 3.00 / 0.10 / 0.11 / 0.08 |

**Expectation: 6/6 correct.** Measured: **6/6** (argmax on logits).

Extra sanity checks (separate scripts, no fitting):

* **IR/B preserved**: IR and B logits of `iter1.Net` equal v1's to 1e-5 on all
  6 windows; the Normal logit (TAU) is untouched.
* **Speed robustness**: the same 6 windows re-scored with `Net(1730/1750/1772/1797)`
  still give OR + 5× Normal (slots move with `rpm`, and the 4×shaft healthy tone
  never lands on a bearing order).
* **Synthetic severity sweep** (`synth_check.py`, impulse trains at the
  characteristic rates, no case data): healthy → OR score ≈ 0.15; synthetic OR
  fault → OR logit 0.12 → 8.66 as severity grows, winning already at mild
  severity; synthetic IR fault → OR score ≤ 0.16 (detected as IR); synthetic ball
  fault → OR score ≤ 1.3 (detected as B). The OR detector is selective for the
  BPFO family and TAU = 3 lies in the gap between the healthy and faulty
  regimes.
