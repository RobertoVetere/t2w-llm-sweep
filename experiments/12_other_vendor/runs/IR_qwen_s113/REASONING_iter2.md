# REASONING — iteration 2

## What I observed

I re-verified iteration 1's result and then looked for further physical
leverage, measuring (separate scripts `analyze3.py`–`analyze6.py`, none of
which is used by the delivered network):

### 1. Iteration 1 already solves the reported error (re-confirmed)
- `iter1.Net` classifies the 6 cases 6/6: the IR window (21 mil spall, 1730 rpm)
  gives IR logit **4.80** vs Normal = TAU = 3.0 (1×BPFI z = 3.88 in the 1–3 kHz
  band, **4.80** in the 3–6 kHz band; 2×BPFI z = 3.17 in the 1–3 kHz band); all
  five healthy windows have every fault-order line at z ≤ 0.43, i.e. a margin of
  ≥ 2.57 z under TAU.
- B and OR logits are **bit-identical** to v1 on all six windows (max diff 0.0).

### 2. New spectral facts (all from the 6 windows)
- **FTF sidebands of BPFI** (the textbook *secondary* inner-race signature):
  z ≤ 0.60 in the network's band-z space (1.79 at most in the full Hilbert
  envelope) in the IR window, z ≤ 0.65 in healthy windows → not separable at
  this fault size (1.79 vs 0.62), so they carry no alarm value here.
- **3rd BPFI harmonic**: z ≤ 0.59 in the IR window, ≤ 0.27 in healthy → nothing
  to gain by keying on it.
- **Healthy machine orders**: the strongest envelope lines of all five healthy
  windows sit at orders ≈ 2.0, 3.95–3.98, 6.9, 7.9, 9.0–9.2, 12.3–12.5, 14.3,
  20.2 × shaft — load/gear tonal structure of the machine. **None** coincides
  with a bearing-fault order (3.585 / 5.415 / 2.357 / 0.398), which is exactly
  why keying the detectors on fault orders alone produces no false alarms.
- **OR→IR crosstalk** (geometry coincidence: 3×BPFO = 10.755 order sits 0.075
  order = 2.2 Hz below 2×BPFI = 10.830): a synthetic OR fault raises the IR
  score to 4.3–4.7 while the OR score is 8.3–8.7. The OR **1st line always
  dominates its 3rd harmonic**, so OR still wins every time; no misclassification.

### 3. Candidate changes considered and rejected (with the physics)
| candidate | verdict |
|---|---|
| FTF-sideband confirmation for IR | rejected — not separable in this case (1.79 vs 0.62 z); requiring it would cost sensitivity on small spalls where the 1st line is already diagnostic |
| add 3rd BPFI harmonic | rejected — z ≤ 0.59 everywhere relevant; every extra line in a max-rule adds false-alarm surface without evidence of benefit |
| exclude 3×BPFO bins from the 2×BPFI window | rejected — the Hann projections have a ~4 Hz main lobe and the two lines are 2.2 Hz apart, so leakage (not bin overlap) dominates; no demonstrated misclassification (OR wins in all synthetic cases) |
| IR: weighted sum instead of max | rejected — a normalised sum dilutes a strong 1st line with a 2nd line still at the noise floor (early spalls); the disjunction "any signature line > TAU" is the correct alarm rule (iter1's argument, re-confirmed) |
| move TAU | rejected — TAU = 3 is v1's a-priori z-threshold; margins here (fault +1.8 z, healthy −2.6 z) give no evidence to move it |
| modify B / OR branches | forbidden — v1's behaviour on those classes must be preserved by reasoning; they are kept bit-identical |

### 4. The real remaining defect (found by testing, not by looking at the 6 cases)
`iter1.Net(rpm)` — and v1's `HandNet(rpm)` — **crash with IndexError at
construction** when a template harmonic falls outside the observable
envelope-spectrum grid (5–600 Hz = 0.5 s window at 1500 Hz envelope rate):
the bin-selection `idx[min(q, len(idx)-1)]` indexes an empty array.
Measured first-crashing rpm: **iter1 ≥ 3365** (2×BPFI = 10.830 order leaves
the grid) and **v1 ≥ 3865** (4×BSF = 9.427 order). 3365–3600 rpm is the normal
range of 2-pole machines — i.e. the delivered net cannot even be *built* for a
large class of machines, while the task states it "will later be moved,
unchanged except for geometry and speed, to other machines". A net that raises
an exception at 3600 rpm is a physically meaningful failure of the
deployment requirement, and fixing it requires no data and no tuning.

## What I changed (in `iter2.py`) and why

**One change only: graceful handling of unobservable (off-grid) harmonics.**
Everything else — bandpass bank, rectification, envelope, per-band z-normalisation,
TAU = 3, the Normal logit, the IR/B/OR templates, the max/sum combination
rules, the head — is exactly iter1's (hence exactly v1's where v1 exists).

A fault harmonic whose frequency is outside 5–600 Hz at the current rpm is
physically **not observable** in this window, so the detector keys only on the
harmonics that are observable:
- **IR (max rule, a disjunction)**: max over the surviving BPFI lines; if no
  line survives the score is identically 0, i.e. "no IR detector", which can
  never win — the same convention v1 itself uses for its absent IR branch
  (constant logit below TAU). The 1st BPFI line alone is the primary signature,
  so the disjunction is still the correct alarm rule with one line.
- **B and OR (v1's normalised weighted sum, a conjunction)**: the same formula
  restricted to surviving harmonics, weights re-normalised by the sum over the
  surviving lines (v1's formula divides by the sum of the class weights, so the
  score remains in z-units — "weighted mean height of the class's observable
  harmonics" — at any speed). No line survives → score identically 0.
- **No fault line of any class observable** (far out-of-design speeds): a dummy
  slot with zero weights keeps all shapes valid; every fault score is 0 and
  only the constant Normal logit TAU can win.

Preservation proof (all measured, `test_iter2.py`):
- state dicts of `iter1.Net(r)` and `iter2.Net(r)` are **bit-identical** at
  1730 and 1750 rpm (all template lines are on-grid there, so the guard is a
  strict no-op);
- on all 6 cases every one of the 4 logits of `iter2.Net` equals `iter1.Net`
  (max diff 0.0), and Normal/B/OR equal v1 (max diff 0.0);
- at every rpm where v1 is well defined, iter2's construction equals v1's/
  iter1's construction — B and OR behaviour is preserved *by construction*,
  exactly as required.

## Verification (all in `test_iter2.py`, `analyze5.py`, `analyze6.py`)

- **6 cases: 6/6**, logits exactly
  win 0 (IR): 3.00 / **4.80** / 0.94 / −0.00 → IR;
  wins 1–5 (Normal): 3.00 / 0.15–0.37 / 0.06–0.37 / 0.06–0.40 → Normal.
- No forbidden substrings in `iter2.py`; `forward` maps (B, 1, 24000) → (B, 4)
  in the order Normal, IR, B, OR.
- **Constructs and stays silent (3, 0, 0, 0) at every tested speed 25–20000
  rpm**, including 3365–5000 rpm where iter1 raises IndexError.
- **High-rpm synthetic burst trains** (physics: each detector must fire on its
  own surviving signature and nothing else):
  - 3600 rpm: IR @1×BPFI → IR 13.6 (2×BPFI off-grid; 1st line alone is enough);
    OR @1×BPFO → OR 8.3; B @2×BSF → B 6.5; healthy → Normal.
  - 4200 rpm (4×BSF off-grid, B renormalised over 2×BSF + 1×BSF): B → 9.2 / 8.0.
  - 5200 rpm (2×BPFO off-grid, OR on 1×BPFO alone): OR → 13.6.
  - 8000 rpm (no BPFI line observable): IR score identically 0 — no false
    alarm; B @1×BSF → 13.6, OR @1×BPFO → 12.7 still detected.
- **Low-rpm end (300 → 25 rpm)**: graceful degradation, no false alarms; the
  surviving-harmonic logic works symmetrically (e.g. at 25 rpm only 2×BPFI is
  observable). Known inherited sensitivity limit, **preserved from v1 by
  design**: a single-line 1×BSF ball burst at 300 rpm scores 2.96 (just under
  TAU) because v1's B template weights the 1st line at 0.2 — changing that
  would alter v1's B behaviour, which the task forbids.

## Which of these cases I expect to get right

All 6 (identical to iteration 1's verified output): window 0 → **IR**
(4.80 > 3.0), windows 1–5 → **Normal** (max fault logit 0.37 < 3.0).
Expected balanced accuracy on the cases: **1.00**, with the additional property
that the net is now constructible at any rpm (measured 25–20000) and degrades
gracefully instead of crashing.
