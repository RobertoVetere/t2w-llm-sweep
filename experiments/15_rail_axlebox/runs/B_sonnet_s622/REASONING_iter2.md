# REASONING iter2

## Observed
- iter1 gets 6/6 on the cases (report_iter1.md): case 0 -> B (7.16), healthy -> Normal (margin ~1 logit, closest is case 5, OR 2.26).
- The remaining physically-grounded defect is the one iter1 itself flagged: the network cannot be built for speeds above ~1500 rpm.
  v1 samples the envelope at 1500 Hz (POOL=32), Nyquist 750 Hz, but the highest template line 3xBPFI (8.81 x 3 x fr) is 880 Hz at
  2000 rpm (task range is 200-2000 rpm and the net will be moved to other bearings, whose BPFI can be higher still). Verified: iter1 fails at 2000 rpm.
- No new evidence on IR/OR (no examples), and the 5 healthy + 1 B windows are already separated, so I change nothing else; any
  further threshold change would be tuning to 6 cases without a physical reason.

## Changed
- The envelope decimation POOL is now chosen from the geometry and speed: top = highest template line*1.02+2 Hz (v1's own tolerance);
  POOL = floor(FS / (2.2*top)) (Nyquist with 10 % margin for the box-car low-pass roll-off), never above v1's 32 and at least 4.
  The envelope-spectrum grid is capped at 0.5*FENV/1.1. The whole-window cage-rate branch now reads the pooling factor from v1
  instead of the module constants. All frequencies still come from t2w_base.fault_orders().
- For rpm <= ~1300 POOL stays 32 and the network is bit-identical to iter1 (checked on the 6 cases: identical logits); at 2000 rpm
  POOL=24 (FENV=2000 Hz), grid to 897 Hz, builds and runs (healthy windows give Normal).

## Expected on these cases
Same as iter1: logits case 0 [3, 1.49, 7.16, -0.40] -> B; cases 1-5 -> Normal. Expected 6/6 (verified by running iter2.py).
Caveats: high speed was checked only for building/running and healthy-window behaviour (the 500 rpm data rescaled is not a real 2000 rpm signal);
healthy margin is ~1 logit; IR/OR remain v1 behaviour, untested.
