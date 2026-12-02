# REASONING iter1

## What I observed
- v1 has no IR path: its IR logit is the constant -10, so the IR window (#0, 14 mils, 1750 rpm) fell to Normal
  (logits N 3.00 / IR -10 / B 1.15 / OR 0.38).
- Envelope spectrum of the IR window (bands 1-3 kHz and 3-6 kHz) shows the classic IR pattern:
  - carrier at BPFI = 5.415 x fr (158 Hz): z = 3.6 in both bands;
  - a comb of shaft-rate sidebands BPFI - k fr: 4.415x (z 3.2), 3.415x (99 Hz, z 3.5), 2.415x (70 Hz, z 4.7), 1.415x (41 Hz);
  - strong 1x, 2x, 3x shaft lines (z up to 6.3).
  The 70 Hz line (BPFI - 3fr) falls inside the BSF tolerance window, which is why v1's B score rose to 1.15.
- The 5 healthy windows: everything at BPFI and BPFI +/- fr is below z = 0.6. Their only notable line is ~4x shaft
  (116 Hz) and ~8x in the 3-6 kHz band (z up to 4.8), far from BPFI and its first sidebands.

## What I changed (only the IR logit; Normal, B, OR are byte-identical to v1)
- Added an IR template: carrier BPFI (weight 1.0) + first sideband pair BPFI-fr / BPFI+fr (weight 0.5) put in one
  slot whose bins are the union of both sidebands, so the existing slot max-pool picks the stronger side.
  Weights are normalised to sum 1, so the IR score is a z-score compared with the same TAU = 3 as B and OR.
- Physics: an inner-race spall rotates with the shaft and passes through the load zone once per revolution, so the
  BPFI impacts are amplitude-modulated at fr (sidebands at BPFI +/- fr). An outer-race defect is stationary and is not
  modulated, so the sideband is what makes the template IR-specific. Sideband weight 0.5: for amplitude modulation each
  sideband carries at most half the carrier amplitude (100 % modulation index).
- Deliberately excluded: 2xBPFI (10.83x lies within the 1 %+1 Hz tolerance of 3xBPFO = 10.75x -> would let OR faults
  vote IR); BPFI +/- 2fr (BPFI-2fr = 3.415x is ~5 Hz from BPFO, inside the Hann main lobe); 1x shaft (also produced
  by imbalance/looseness, not fault-specific).
- All orders from `t2w_base.fault_orders()`; same tolerance rule (1 % + 1 Hz) as v1. No threshold was tuned.
- Checked: on random inputs at 1730/1750/1772/1797 rpm the Normal/B/OR logits equal v1's exactly, so v1's B/OR
  behaviour is preserved except where the new IR score is above both TAU and the B/OR score.

## Expected results on these cases
| # | true | predicted | logits N/IR/B/OR |
|---|---|---|---|
| 0 | IR | IR | 3.00 / 3.46 / 1.15 / 0.38 |
| 1-5 | Normal | Normal | 3.00 / <= 0.35 / <= 0.31 / <= 0.32 |
6/6 correct (balanced accuracy 1.0). Margin on the IR window is modest (3.46 vs 3.00), driven by the 1-3 kHz band.

## Risks / ideas for next iterations
- Smaller or noisier IR faults may score below 3 (carrier z ~3.6 here). A further IR-specific piece of evidence would be
  the whole lower-sideband comb (BPFI - k fr, k=2..4 were all z>3 here), but BPFI-2fr and BPFI-3fr sit close to BPFO
  and BSF, so it would need care for OR/B windows.
- B faults: 2xBSF + 2FTF = 5.51x is ~3 Hz from BPFI at 1797 rpm; if a B window shows strong second-order cage
  sidebands it could raise the IR score. It must still beat the B score to change the prediction.
