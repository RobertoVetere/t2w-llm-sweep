# STOP (iteration 2)

iter1 already classifies all 6 cases correctly (report_iter1.md: balanced accuracy 1.00, no errors).
- IR window: IR logit 7.85 against Normal 3.00 (margin 4.85).
- 5 healthy windows: IR logit 0.09 to 0.33, B and OR logits 0.02 to 0.38, all far below the Normal logit of 3.00 (margin more than 2.6).

There is no remaining failure to explain, and no physical argument for a further change.
Any new weight or threshold would be tuned to these 6 windows with nothing to validate it, which risks breaking the B and OR behaviour inherited from v1.
Adding the 3xBPFI harmonic was considered and rejected. It is weak (z 1.6 to 3.6 here) and can fall outside the 600 Hz envelope grid at higher speeds.
iter1.py (IR template at BPFI and 2xBPFI, taken from fault_orders()) stays as the current network.
