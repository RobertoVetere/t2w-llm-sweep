# STOP (iter2)

Current network (iter1) classifies all 6 cases correctly (report_iter1.md, balanced accuracy 1.00):
the OR window gives OR logit 7.59 vs Normal 3.00; the 5 healthy windows give OR score <= 0.34 and
IR/B scores <= 0.28, far below TAU = 3.

There is no remaining error to explain. Any further change would be tuned to no failing evidence:
- The only possible edits (e.g. adding the FTF or 2x-shaft lines seen at z 5.2 / 3.5 in the 3-6 kHz band
  of the single OR window, or lowering TAU) would be fitting to one window, with no physical basis
  (those lines are not part of a standard outer-race signature for a fixed load zone) and would risk
  false alarms, which v1 never had.
- IR/B behaviour is preserved by construction and there are no IR/B examples to justify changes.
Known untested risk (cannot be resolved without data): a strong IR/B fault with energy coincident with
BPFO lines could raise the OR score. Needs IR/B counterexamples before any change.
