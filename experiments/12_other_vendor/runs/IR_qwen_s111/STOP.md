# STOP — iteration 2

**Decision: no further change with a physical explanation exists. I do not write `iter2.py`;
the iter1 network (v1 pipeline + the inner-race detector) remains the design.**

## Why stopping is the physically correct move

1. **The only observed error is fixed, with wide, physically explained margins.**
   On the 6 cases the current design (iter1) scores 6/6 (re-verified this iteration,
   `test_iter1.py`):
   - fault window (7 mil IR, 1730 rpm): IR logit **7.85** vs Normal 3.0 (margin 4.85);
   - 5 healthy windows: largest fault-class score **0.38** vs Normal 3.0 (margin ≥ 2.62).
   The IR score comes from the textbook inner-race impact-train signature — see the
   measurements in `REASONING_iter2.md`.

2. **Every candidate further refinement was examined and rejected on physical grounds**
   (details and numbers in `REASONING_iter2.md`):
   - *add the 3rd harmonic 3×BPFI to the IR template*: the 3rd harmonic is present but
     weak (z ≈ 2.5–3.5, geometric decay 9.0 → 6.7 → 3.5). Adding it with a decaying
     weight **reduces** protection against the real false-alarm mode (a single spurious
     tone on the BPFI bin: with re-normalised weights (1, 0.5, 0.25), a lone line of
     z = 6 already scores 0.571·6 = 3.43 > 3, whereas the current (0.5, 0.5) rule only
     ties at exactly 3.0), and it lowers the already-correct fault margin. Net: a loss.
   - *require the 1×-shaft sidebands BPFI ± fr*: in this fault they are only z ≤ 0.63,
     because their depth depends on where the spall sits in the load zone (they can
     vanish entirely). Requiring them would re-introduce exactly the v1 miss.
   - *raise TAU above 3*: the 3σ level is the a-priori, unit-free choice (0.13 %
     per-line exceedance, O(1) inspected lines per class). No false alarm has ever
     been observed at 3σ to justify raising it, and raising it increases the miss
     probability for small faults (this one is 7 mil; a 1–2 mil fault can score 3–4).
   - *multi-band AND gate (require >3σ in two carrier bands)*: a small fault may excite
     a single carrier resonance; the AND gate trades false-alarm safety for missed
     small faults — the opposite of what this monitor must preserve.
   - *a detector at 4× shaft*: the strongest healthy line in these data (z 3.7–5.1 in
     all 5 healthy windows, at 115.3/116.7 Hz = exactly 4×fr) is a healthy machine
     tone. Templating it would create false alarms; leaving it out is correct.

3. **The design is closed under the required generality.** Every fault frequency is
   `order × rpm/60` with orders from `t2w_base.fault_orders()`; the tolerance windows
   (1 % of line + 1 Hz grid step) and TAU = 3 are dimensionless or scale with rpm, so
   the network moves to other geometries and speeds without any change (verified: the
   fault window scores 7.85 at its true speed and 0.03 when queried 1 % away; a single
   net at 1740 rpm still classifies all 6 windows correctly). B and OR are
   byte-identical to v1, so their (unobserved) behaviour is preserved by construction.

4. **The only remaining "risk" in the data is quantified and bounded, not fixable in
   the network.** The healthy 4×fr tone sits ≥ 0.9 Hz outside every template window for
   300–3000 rpm (worst case 0.90 Hz to the 1×BPFO window at 300 rpm), and even if its
   ±2 Hz skirt (z ≈ 2) were admitted into a window, the equal-weight line+harmonic
   rule caps that class score at ≈ 1.0 < 3. No network change removes the tone (it is
   not a fault signature) and none is needed.

Further iterations on this dataset would only re-weight the same two confirmed lines
or move TAU, i.e. tune against 1 fault + 5 healthy windows — the regime the rules
explicitly forbid. The physically complete design is: *per carrier band, rectified
envelope at 1500 Hz, 8-phase Fourier magnitudes, per-band z-score, and per class a
weighted (equal-weight) check of the geometrically predicted impact line plus its
first harmonic against the a-priori 3σ level, orders taken from the bearing geometry.*
