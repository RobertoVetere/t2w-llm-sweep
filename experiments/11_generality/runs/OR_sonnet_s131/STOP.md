# STOP (iter2)

iter1 already classifies all 6 cases correctly (re-run: OR window logits N/IR/B/OR = 3.00/0.21/0.12/8.67; the 5 healthy windows have OR logit 0.15-0.32 vs Normal 3.0, IR/B unchanged from v1).

There is no remaining error on these cases, so any further change would have no evidence behind it. The OR margin is large (8.67 vs 3.0 threshold; healthy max 0.32), so no threshold needs adjusting.
Changing IR/B (no examples available) or adding OR terms such as 3xBPFO or resonance-band weighting would be speculation, and could break behaviour on other machines. I did not find a change with a physical justification tied to an observed failure, so I wrote no iter2.py. iter1.py remains the current best network.
