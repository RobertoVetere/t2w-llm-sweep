# REASONING iter2

## What I observed
- iter1 (v1 plus an OR template using BPFO and 2xBPFO with weights 1 and 0.5) gets 6/6 on the cases. The OR window scores 9.41 against TAU = 3. The healthy windows score between 0.06 and 0.49 on OR.
- In the OR window the BPFO line sits where the kinematics put it: it peaks at 103-104 Hz against a computed 103.4 Hz. 2xBPFO peaks at 206-207 Hz (z = 6.8). There is no sign of slip outside the 1% tolerance.
- A new finding from the healthy windows (`tools/shaft_lines.py`): the envelope spectrum has lines at integer shaft orders that do not come from the bearing.
  - 4x shaft reaches z = 2.8 to 5.0 in the 3-6 kHz band in all 5 healthy windows, which is above the alarm level TAU = 3.
  - 8x reaches about 2, and 1x and 2x reach about 1.5.
  - These are rotor or drive lines (looseness, coupling) on a healthy machine.
  - On the SKF 6205 no OR line lands on them: BPFO = 3.585x and 2xBPFO = 7.17x are at least 4.9 Hz from any integer order. But the network will be moved to other geometries with no other change. There, a BPFO harmonic that falls on an integer shaft order would raise an OR alarm on a healthy machine. Example: the fan-end SKF 6203 has BPFO = 3.05x, 3.1 Hz from 3x shaft.
- iter1 excluded 3xBPFO by hand because it collides with 2xBPFI. That choice is only valid for this one geometry.

## What I changed
The OR template is now produced by a rule that does not depend on the geometry, instead of a fixed list. The Normal, IR and B paths are unchanged from v1. Every frequency comes from `fault_orders()`.
- **Candidates.** The candidates are h·BPFO for h = 1..4, with an amplitude prior of 1/h. The envelope of a train of short impacts, after the AvgPool low-pass, has harmonics that fall off roughly as 1/h. For h = 1 and 2 this gives exactly iter1's weights of 1 and 0.5.
- **Rejection.** A candidate is rejected if one of these lies within its v1 search window (1% + 1 Hz) plus one grid bin:
  - (a) an integer shaft harmonic. These are the rotor lines observed above.
  - (b) a line that an IR or ball fault produces strongly: k·BPFI (k = 1..3), the IR template's ±1x sidebands, BSF, or 2, 4 and 6 x BSF. A spalled ball hits both races once per spin, so even BSF harmonics dominate.
  - (c) the edge of the envelope grid.

  The extra bin is there because a line whose centre is one bin outside the window still leaks about 0.85 of its Hann-lobe peak into the edge bin.
- **Selection.** The first two surviving candidates form the template, as in iter1.
- **No clean line.** If no candidate survives, the OR logit stays at v1's constant of -10, which never wins. At that resolution an OR line cannot be told apart from rotor or other-fault lines, and this keeps v1's "no false alarms" behaviour.
- **Check on this bearing.** For the SKF 6205 at 1730, 1750, 1772 and 1797 rpm, the rule selects BPFO (weight 1) and 2xBPFO (weight 0.5). The weights are bit-identical to iter1 (`tools/eval2.py` checks this).
- **Check on another geometry.** As a check of the rule only, I swapped in the 6203 geometry. BPFO (3.05x) and 2xBPFO (6.11x) are rejected for sitting on 3x and 6x shaft, and the rule falls back to 3xBPFO and/or 4xBPFO, depending on speed.

## Expected results on these cases
The outputs are identical to iter1:

| # | true | logits N/IR/B/OR | pred |
|---|---|---|---|
| 0 | OR | 3.00 / 0.33 / 0.15 / 9.41 | OR |
| 1-5 | Normal | OR between 0.06 and 0.49, IR/B ≤ 0.33 | Normal |

I expect all 6 to be correct (balanced accuracy 1.0). IR and B behaviour is preserved because their weights are v1's.

## Limits
The new rule matters only for transfer to other geometries. The one-bin guard is a choice made by inspection: the 4x line drops from z = 5.0 at its peak to about 4.3 one bin away and about 2.5 two bins away. IR and B have the same latent exposure to integer shaft lines, but I left them as v1 because there are no IR or B examples here to confirm a change.
