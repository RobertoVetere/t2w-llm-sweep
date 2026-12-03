# STOP (iteration 2)

iter1 already classifies all 6 cases correctly (balanced accuracy 1.00). Re-running it gives:
- BRB case: logits [0, 0.38, -100, -1.92], so BRB wins.
- 5 Healthy cases: BRB logit between -0.73 and -1.58, SE logit between -1.02 and -1.61, so Healthy wins.

The only weak point is the BRB margin, 0.38 logit, which is about 2.3 dB. The gap between the BRB case and the
worst Healthy case is about 1.1 logit (about 6.7 dB). That gap is a property of these signals: the broken-bar line
is -34 dB and the healthy lower-band noise reaches -37 to -40 dB.

Any further change would be one of three things:
- Lowering BRB_THR_DB or FLOOR_MARGIN_DB. This has no physical argument. It would be fitting a threshold to one
  BRB window, and it would reduce the false-alarm protection that the Rayleigh argument gives on other motors.
- Changing the upper-line allowance again, from 30 dB to something else. That is again a value picked from the
  data, and its physical basis (inertia filtering of the speed-ripple line) is already used in iter1.
- A different detector, for example the (1-2s)f line tracked against the slip estimated from the current. One BRB
  window cannot validate it, and it risks the behaviour on the other motors and classes.

I found no further change with a physical explanation, so I am keeping iter1 as it is and have not written iter2.py.
