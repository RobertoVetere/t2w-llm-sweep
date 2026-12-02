# STOP (iteration 2)

I re-ran iter1 on the 6 cases. It classifies all of them correctly (6/6). The IR window gets logits N/IR = 3.00/3.80.
The 5 healthy windows have an IR logit of at most 0.33, against a Normal logit of 3.00.

There are no remaining errors to explain. Any further change would be tuning to one IR window:
- Raising the IR weight or lowering TAU would widen the 0.8 margin. That is fitting to a single case,
  and TAU = 3 is the a-priori alarm level. It would also put false alarms at risk on other machines.
- The 1x/2x shaft and BSF lines are also high in the IR window. They are not IR-specific, since unbalance
  and misalignment produce them too, so they must not be used.
- There are no B or OR examples, so their behaviour is preserved by leaving them untouched.

I found no further change with a physical explanation, so iter1.py stays as the current network and I wrote no iter2.py.
