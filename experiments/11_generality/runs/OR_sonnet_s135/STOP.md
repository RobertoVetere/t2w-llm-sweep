# STOP (iter2)

iter1 already classifies all 6 cases correctly (report_iter1.md: balanced accuracy 1.00; OR window logit 9.41 vs Normal 3.00;
healthy windows have OR logit 0.06-0.49, well under TAU=3). There is no remaining error on these cases to explain.

Any further change would be unjustified by this data:
- Moving TAU or the OR harmonic weights would be tuning on a single OR window and 5 healthy ones, which the rules forbid and
  which would not be physically grounded.
- Adding new templates (e.g. shaft-speed sidebands for OR) has no evidence here; OR faults at a stationary load zone are
  expected to show pure BPFO lines, which is what the template uses.
- IR and B behaviour is unchanged from v1 and cannot be tested here; changing it would be speculation.

The one known open risk (IR/B windows leaking energy at BPFO and being called OR, or vice versa) needs IR/B/OR examples
to examine. Wait for new failure cases before changing anything.
