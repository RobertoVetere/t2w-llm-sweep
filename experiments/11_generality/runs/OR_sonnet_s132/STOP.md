# STOP (iteration 2)

iter1 already classifies all 6 cases correctly (re-verified: OR window logits N 3.00 / OR 5.01; healthy windows
OR logit 0.21-0.60 vs Normal 3.00). No remaining error exists to explain.

Any further change would have no physical justification from this data:
- Raising/lowering the OR z threshold (2.0) or adding 2xBPFO would be tuning to one OR window; 2xBPFO z=0.4 there,
  so adding it would only dilute the evidence.
- The IR and B paths are identical to v1 and have no examples here; touching them would be speculation.
- The thin point (single OR window at z=3.3 in one band, 2.2 in another) is a limitation of having one example,
  not something a physical argument can fix. New OR/IR/B errors are needed before changing anything.
So iter1.py stands; no iter2.py is written.
