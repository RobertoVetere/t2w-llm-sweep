# STOP (iteration 2)

No new `iter2.py` is proposed. `iter1.py` stays the current network.

## What I checked
- `report_iter1.md`: iter1 gets all 6 cases right (balanced accuracy 1.00). The OR window #0 is called OR
  (logits N/IR/B/OR = 3.00 / 0.69 / 0.75 / 3.34) and the 5 healthy windows stay Normal, with OR evidence
  between 0.14 and 0.40.
- I recomputed the per-band z-scored envelope spectra around BPFO (+-4 Hz):
  - OR window: there is a broad line centred on BPFO. Its peak is z = 3.3 in 1-3 kHz and 2.2 in 3-6 kHz.
    The width (about 5 Hz) matches the Hann main lobe of a 0.5 s envelope record, so it is not slip smearing
    that a wider slot would recover.
  - Healthy windows: |z| <= 0.4 at every bin within +-4 Hz of BPFO, in both bands.
- iter1 leaves the Normal, IR and B logits exactly as in v1 (it reuses v1's layers unchanged). The OR slot is
  built from `fault_orders()`. Harmonics that would collide with IR or B lines are dropped automatically, so
  for the 6205 only the BPFO fundamental is used.

## Why I stop
These cases give no new failure. The only weakness left is the thin OR margin on window #0 (0.34 z above
TAU). Every change I considered would raise that margin only by using this one window, and none has a physical
argument that stands without it:
- **Fuse the 1-3 kHz and 3-6 kHz bands (sum or RMS of z).** The two bands see the same impacts, so their
  noise is correlated, not independent. A sum would no longer be a z-score, and TAU = 3 would lose its meaning.
  The healthy windows already reach z = 4.3 elsewhere in the 3-6 kHz band, so on other machines a fused
  statistic risks false alarms. v1's main strength is that it never raises false alarms.
- **Lower the OR threshold below TAU.** That would mean picking a threshold from one positive example. IR and
  B use TAU = 3, fixed a priori, and OR should be held to the same standard.
- **Widen the BPFO slot or add 2x BPFO.** The slot already covers the 1 % slip plus the grid spacing. For this
  geometry, 2x BPFO overlaps 3x BSF, so adding it would let ball faults feed the OR logit. That would break the
  rule of preserving IR and B by reasoning.

Any of these would amount to tuning on the case set, not to a physical correction. The network is left as
iter1, which is correct on all 6 cases.

## Expected result (iter1, unchanged)
6/6 correct: window #0 is called OR and windows #1-#5 are called Normal.
