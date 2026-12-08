# REASONING — iter1

## What I observed
- In `t2w_base.HandNet`, `templates()` only defines class **B**; the score matrix `H` only fills the B row, and the
  head maps the 3 score channels to logits IR/B/OR. Result: the IR and OR logits are the constant **0** for every
  input, while Normal is the constant TAU = 3. v1 could **never** output IR or OR, whatever the vibration. The field
  miss (IR fault classified Normal) is a structural bug, not a threshold problem. It also explains "never a false
  alarm": two of three detectors did not exist.
- The 5 healthy windows (1730 rpm) have envelope z-scores near 0 at BPFI, BPFO and their harmonics (report_v1),
  so adding these detectors should not create false alarms.

## What I changed (`iter1.py`, class `Net(rpm)`)
Same front end as v1 (band-pass bank, rectification, envelope at 1500 Hz, Fourier modulus, per-band z-score, bin
gather with tolerance 1 % + 1 Hz, max over bands, Normal = TAU). B detector unchanged (checked: B logit identical to
v1 to 1e-5). Added, with all frequencies from `t2w_base.fault_orders()`:
- **IR**: BPFI (w 1), 2xBPFI (w 0.5), BPFI ± 1x shaft (w 0.25 each). The inner-race defect rotates with the shaft
  through the load zone, so its impact train is amplitude-modulated at 1x, producing shaft sidebands.
- **OR**: BPFO (w 1), 2xBPFO (w 0.5). Outer-race defect is stationary in the load zone: unmodulated line. 3xBPFO is
  deliberately excluded because 3·BPFO = 10.755 lies within 0.7 % of 2·BPFI = 10.830, inside the bin tolerance.
- Per-class weights are normalised to sum 1 so every class score is a weighted mean z-score compared with the same TAU.
- Lines outside the 5–600 Hz envelope grid are skipped (generalisation to faster machines).

## Checks (separate script `tools/check_iter1.py`, not used to set any weight)
- Cases: logits Normal 3.0 vs max fault score 0.43 → all 5 predicted Normal, margin > 2.5 z.
- Synthetic sanity check (healthy window + decaying 3.5 kHz resonance impulses at the fault rate, IR modulated at
  1x): each fault type is classified as its own class once strong enough (IR, B, OR at amplitude 0.3; OR and B
  already rise at 0.1). No cross-class confusion seen. IR needs a stronger signal than OR because the modulation
  spreads energy into sidebands; this is a known limit, not tuned away.

## Expected result on these cases
5/5 Normal (balanced accuracy 1.00 on the class present). Behaviour on B faults is identical to v1; IR and OR
faults can now be detected at all, which v1 could not.
