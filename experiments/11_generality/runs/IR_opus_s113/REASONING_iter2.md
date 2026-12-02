# REASONING iter2

## Observed
- iter1 was accepted: 6/6 on these cases (IR window: IR logit 3.86 vs Normal 3.00; healthy IR scores 0.22-0.44).
  There is no new failure on the cases, so this iteration looks at how iter1 would behave on the classes
  we have no examples of (B, OR), which must be preserved by reasoning.
- iter1's REASONING checked overlaps only between *template* lines (closest: 2xBPFI vs 4xBSF). It did not
  check the harmonics an OR fault actually produces. For the 6205 geometry from `fault_orders()`:
  2xBPFI = 10.830x and 3xBPFO = 10.755x shaft speed, i.e. 0.7 % apart. At 1730-1797 rpm that is 2.2 Hz,
  inside the slot tolerance (1 % + 1 Hz = 4.1-4.2 Hz). An outer-race fault, whose envelope spectrum is a rich
  BPFO harmonic series, therefore feeds the 2xBPFI slot, and that slot carries 40 % of the IR score.
- Zoom on the IR window (scratch/look.py): the 2xBPFI peak is at 311 Hz, which is 2x the observed BPFI peak
  (155.5 Hz; the real BPFI sits ~0.4 % below the kinematic value because of slip). The BPFO slot in that window
  is ~0 (z 0.3 / -0.1), so the energy is genuine IR, not an OR leak.
- Synthetic check (scratch only; an impulse train at BPFO ringing at 3.5 kHz, plus noise; not one of the cases):
  iter1 gives IR score 2.26 (1730 rpm) / 1.69 (1797 rpm) on a pure OR fault. OR still wins there (8.1), but with
  weaker OR faults or more 1x content this leak could turn an OR window into IR, or (more realistically) keep
  2xBPFI evidence alive on OR machines.

## Changed
One explaining-away term, everything else byte-for-byte iter1 (B and OR logits are unchanged from v1):
- `inhibition()` searches, from the geometry, every IR template line for an OR harmonic k*BPFO (k = 2..4) that
  falls inside that line's slot tolerance. With the 6205 it finds 2xBPFI ~ 3xBPFO at every speed. Nothing is
  hard-coded, so a different bearing gets a different (or empty) inhibition.
- For such a collision the IR score subtracts `w * relu(z(BPFO))` in the same band, where w = 0.4 is the
  normalised weight the template already gives the colliding line. Physical argument: the envelope spectrum of a
  periodic train of decaying impacts has lines that fall with harmonic order (finite pulse width, and speed jitter
  smears the k-th harmonic k times more), so z(3xBPFO) <= z(BPFO). The OR series can therefore explain at most
  relu(z(BPFO)) of the slot, and that is exactly what is removed. The relu stops a negative BPFO z from adding
  IR evidence.
- Implementation: a second `nn.Linear` (`inhib`, one non-zero weight = -0.4) on `relu(g)`, added to the template
  sum before the max over bands. Standard layers, no fitting. Synthetic OR: IR score 2.26 -> 0.57 and
  1.69 -> 0.68, with OR still at 8.1-8.3.

## Expected result on these cases (verified by running iter2)
| # | true | logits N/IR/B/OR | pred |
|---|---|---|---|
| 0 | IR | 3.00 / 3.75 / 0.94 / 0.00 | IR |
| 1-5 | Normal | 3.00 / 0.09-0.37 / <=0.37 / <=0.40 | Normal |
6/6, balanced accuracy 1.0. The IR margin falls slightly (0.86 -> 0.75) because the IR window has
z(BPFO) = 0.3 of noise in the 1-3 kHz band. Healthy IR scores fall too (no new false alarms possible: the term
only subtracts).

## Not changed (and why)
- BPFI +-1x sidebands: physically IR-specific, but weak here (<= 1.4). With no failing case they would only add
  noise slots. Kept as the next candidate if a small IR fault is missed.
- 4xBSF (9.43x) is close to BPFI+4fr (9.415x), so an IR fault's 4th-order sideband could leak into the B score.
  On this window the B score is 0.94. Changing it would touch v1's B logit, so I left it and only note it.
- 2xBPFI (10.83x) is 4.9 Hz from 11x shaft; Hann leakage from a strong 11x (looseness) could reach the slot edge.
  It is not seen in these cases, so I only note it.
