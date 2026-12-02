# REASONING iter1

## Observed
- v1 on the ball-fault window: scores IR/B/OR = 0.77/1.31/1.98 vs Normal logit 3.0, so Normal wins. Healthy windows: B score <= 0.37.
- Envelope spectrum of the ball window (bands 1-3 kHz and 3-6 kHz) has lines at 0.42 x shaft (FTF=0.398), 2.36 (BSF), 4.71 (2xBSF), and raw/envelope kurtosis is high (2.6 raw). Healthy windows have only a steady 4x/8x-shaft line (not a fault order, outside the 1% tolerance) and 1x/2x.
- v1's B score averaged 2xBSF, 4xBSF, BSF; the 4xBSF line is absent in this window, diluting the score. The OR score (1.98) is partly spurious: a line at 3.53 x shaft falls near BPFO.

## Changes
1. B template: 2xBSF (1.0), BSF (0.5), FTF (1.0), all from fault_orders(); 4xBSF removed. Physical reason: a ball orbits with the cage, so its impacts are amplitude-modulated at FTF; this is a standard ball-fault signature. Dropping 4xBSF is a judgement (weak faults lose high harmonics in the 3-6 kHz band); it was suggested by this one window, so treat as weakly supported.
2. B logit gain 2.0 (prior argument: ball defects are intermittent and slip, so lines are weaker than IR/OR at equal severity). IR and OR templates and gains are unchanged, so their v1 behaviour is preserved except that nothing in B can now exceed 3 unless z of the weighted lines is >1.5.
Gain 2.0 and the template change were chosen by inspection from this window; no fitting or search was run.

## Expected on these cases
Ball window: B logit 4.2 vs Normal 3.0, OR 1.98 -> predicted B. Healthy windows: B logits 0.2-0.78 << 3 -> Normal (5/5). Expected balanced accuracy 1.0 on these 6.
Risks: a true OR fault with weak lines could now be outranked by B only if B logit > OR; real OR faults give z>>3 so should still win. Sensitivity to FTF may rise false alarms from low-frequency (<12 Hz) drift on other machines; the 3.0 threshold with gain 2 leaves ~4x margin on the healthy windows seen.
