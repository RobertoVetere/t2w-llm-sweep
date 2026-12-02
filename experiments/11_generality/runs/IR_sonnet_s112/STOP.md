# STOP (iter2)

State: iter1 already classifies all 6 cases correctly (5 Normal, 1 IR; report_iter1.md, balanced accuracy 1.00). Its B and OR
logits are identical to v1, so behaviour on the unseen B and OR classes is preserved.

I looked for a further physically motivated change and found none that the data supports:
- Margin on the IR window is thin (IR 3.80 vs Normal threshold TAU=3.0), but the healthy windows have IR logit <= 0.35, so the gap
  is wide on the false-alarm side. Lowering TAU or rescaling the IR weight would mean picking a number from this one window, which is
  not a physical argument and would risk false alarms on B/OR machines.
- Shaft-speed sidebands (BPFI +/- 1x), the idea left open in iter1: I measured the envelope z at BPFI-1x and BPFI+1x in the two
  low bands. In the IR window they are 0.8/0.4 (1000-3000 Hz) and 1.5/0.6 (3000-6000 Hz), well below the BPFI line. They add no evidence here.
- 2xBPFI is 3.8 in the 1000-3000 Hz band and 0.8 in the 3000-6000 Hz band, so the existing 1.0/0.5 harmonic weighting is already
  reasonable. Changing it would be fitting to one case.
- Other lines that are elevated in the IR window (1x, 2x shaft, BSF at 4.3) are not specific to IR (they belong to unbalance or
  misalignment, and to the B template). Using them would damage the B/OR behaviour or add false alarms.

With one fault window, any further change would be tuning to that case, so I stop with iter1 as the result.
