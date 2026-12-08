# REASONING iter1

## Observed (tools/probe.py: z-scored envelope spectrum per band, v1 front end)
- Ball-fault window (#0, 21 mils, 1730 rpm): in band 3-6 kHz the line at **BSF** (2.357x, ~68 Hz) has z = 4.9,
  the strongest line in the spectrum. **2xBSF** is only 2.2 (band 1-3 kHz: 2.5) and **4xBSF** < 1.
  The cage line **FTF** (11.5 Hz) has z = 3.6 in band 1-3 kHz and 1.9 in 3-6 kHz. BSF +/- FTF sidebands are weak (1.0-2.1).
- v1's B template weights 2xBSF : 4xBSF : BSF = 1 : 1 : 0.5, so the score is (0.5*4.9 + 2.2 + 0.7)/2.5 = 2.17 < TAU = 3 -> Normal.
- Healthy windows: every fault line z <= 0.7 in all bands. Their only strong line is a machine line at ~114 Hz (3.95x shaft)
  plus 1x/2x shaft; none coincide with BSF or FTF.

## Diagnosis
v1 encoded only one ball-fault mechanism: a spall hitting both races each spin (2xBSF dominant). A ball spall reaches
the contact path only for some orientations of the ball's spin axis; with one-race contact the impacts repeat once per
spin (BSF itself), and because the ball travels with the cage, the defect passes through the load zone at FTF, which
shows up as an FTF line in the envelope. This window shows exactly that pattern (BSF + FTF, weak 2xBSF).

## Change (iter1.py)
- Front end, IR and OR templates, tolerances, TAU and Normal logit: identical to v1.
- B = max(B_double, B_single):
  - B_double = v1 B template (keeps v1 behaviour on double-impact ball faults);
  - B_single = weighted mean of BSF (weight 1) and FTF (weight 0.5), same primary/secondary 1 : 0.5 ratio v1 uses.
    FTF is required as support so a single stray line at BSF on another machine is not enough by itself.
- All frequencies come from `t2w_base.fault_orders()` / `templates()`; nothing taken from the cases.

## Expected / measured on these 6 cases
| # | true | v1 | iter1 logits N/IR/B/OR | iter1 |
|---|---|---|---|---|
| 0 | B | Normal | 3.00 / 0.50 / 3.86 / 1.23 | B |
| 1-5 | Normal | Normal | 3.00 / <=0.21 / <=0.31 / <=0.31 | Normal |

6/6 correct (balanced accuracy 1.0). Margin on the fault: 0.86 above TAU.

## Effect on classes without examples (reasoning)
- IR and OR scores are computed exactly as in v1, so they are unchanged.
- B can only go up. It could steal an IR/OR window only if that window had a strong line at BSF (2.357x) with an FTF line too,
  stronger than its own BPFI/BPFO evidence; BSF is a non-integer order far from BPFO (3.585x), BPFI (5.415x) and the
  BPFI +/- 1x sidebands, so this is unlikely. A cage-related problem with an FTF line would still need BSF to exceed TAU.
- Risk to watch: on healthy machines, false alarm needs z(BSF) + 0.5 z(FTF) > 4.5; healthy values here are ~0.2.
