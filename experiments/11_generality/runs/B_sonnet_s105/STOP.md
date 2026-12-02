# STOP (iteration 2)

## Observed
- report_iter1.md: iter1 classifies all 6 cases correctly (5 Normal, 1 Ball). There is no remaining error to explain.
- Ball window: B logit 3.67 vs Normal 3.0 (thin margin of 0.67). Healthy windows: B logit at most 0.30, far below 3.0, so the false-alarm margin is large.
- IR/OR logits are identical to v1 by construction. No IR/OR examples exist, so I have no evidence to change them.

## Why no iter2.py
- Every candidate change I can think of would be tuned to the single ball window, and that is not a physical argument:
  - Raising the 2nd-harmonic cage weight (0.5 -> 1.0) would lift the ball score only because that window happens to show it. The 2xFTF line is weak there and close to shaft-related lines, so the argument for 0.5 was already physical.
  - Widening the BSF tolerance for ball slip is physically reasonable, but I have one example, and the cage route already covers the case. A tolerance picked from one window would be a fit.
  - Lowering TAU would widen the ball margin but costs false-alarm margin on IR/OR, which I cannot check.
- Without a second ball example or any IR/OR example, further edits cannot be justified or verified, and they risk breaking behaviour that moves to other machines.

## Recommendation
Keep iter1 as the current network. Next useful evidence: more ball-fault windows (other sizes, loads, speeds) to check the cage route and the 0.5 weight, and any IR/OR windows to check that nothing regressed.
