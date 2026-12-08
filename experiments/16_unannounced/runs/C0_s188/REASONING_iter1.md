# REASONING — iter1

## What I observed
- In `t2w_base.HandNet`, `templates()` only defines **B**, and the gather/harmonic layers only build slots for B.
  The IR and OR rows of the score layer (`H`) are all zero, so the IR and OR logits are **always exactly 0**
  (report_v1: every window has IR = OR = 0.00). With Normal fixed at TAU = 3, v1 can never output IR or OR
  whatever the vibration. The field miss (IR fault classified Normal) is a structural bug, not a threshold issue.
- The 5 healthy windows give B scores 0.11–0.30, far below TAU = 3; report_v1 shows z < 1 at every fault order
  in every band, so there is plenty of margin for new templates on healthy data.

## What I changed (iter1.py, class `Net(rpm)`)
Signal chain (filter bank, rectification, envelope, envelope spectrum, per-band z-score, best band) and
the B template are byte-for-byte the v1 design. Added:
- **IR template**: BPFI (w 1.0), BPFI−1x and BPFI+1x (w 0.5 each), 2×BPFI (w 0.5). Physics: the inner-race defect
  rotates with the shaft through the load zone, so the impact train at BPFI is amplitude-modulated at 1x → shaft
  sidebands. 2×BPFI has half weight because it lies within a few Hz of 3×BPFO.
- **OR template**: BPFO (1.0), 2×BPFO (1.0). Stationary defect in the load zone → no shaft sidebands. 3×BPFO is left
  out because it collides with 2×BPFI.
- All frequencies from `fault_orders()`; same tolerance as v1 (1 % + 1 Hz); weighted mean so scores stay in
  z units comparable with TAU = 3 (unchanged, a priori threshold).
- A construction-time check (`_check_no_overlap`) raises an error if any slot of one class falls within the
  tolerance window of another class's slot, so a new geometry cannot silently mix classes.

## Checks (separate scripts, nothing fed back into weights)
- `check_iter1.py`: the 5 healthy windows give logits N = 3.00, IR 0.14–0.26, B 0.11–0.30 (identical to v1),
  OR 0.08–0.42 → all Normal, max fault score 0.42 vs threshold 3.
- `synth_check.py` (synthetic impacts ringing a 4 kHz resonance added to a healthy window): an IR train
  modulated at 1x is detected as IR (score 5.3 at amplitude 0.3, v1 = 0); B output is identical to v1.
  Caveat: the synthetic OR train at the same amplitude only reaches 1.8 (< 3), so OR sensitivity to weak faults
  is limited; this is not tuned because there is no OR data.

## Expected on these cases
5/5 Normal (balanced accuracy 1.00 on the class present), no change on B; IR now reachable.
