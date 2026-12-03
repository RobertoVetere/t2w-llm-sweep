# REASONING, iteration 1

## What I observed
- All 6 windows run at 500 rpm (fr = 8.33 Hz), so BPFO = 6.185 x fr = 51.5 Hz, BPFI = 73.5 Hz and 2xBSF = 45.0 Hz.
- Case 0 (OR): in the full 4 s envelope spectrum (0.25 Hz bins) the BPFO line is about 29x the local median floor in the
  1-3 kHz band and 11x in the 3-6 kHz band. 2xBPFO is about 16x and 3xBPFO about 8-10x. This is a clear, textbook
  outer-race signature (analysis script `ana/a1.py`).
- Healthy cases 1-5: no line at any fault frequency rises above about 3.4x the local median in any band. Their largest
  peaks are shaft harmonics (1x, 3x). They have very high kurtosis (up to 68, compared with 4.6 for the faulty window),
  which comes from broadband impacts such as rail joints. So impulsiveness is not a usable fault indicator on this line,
  but periodicity at a fault frequency is.
- Why v1 missed it: v1 works on 0.5 s chunks, which gives 2 Hz bins. At axle speeds the lines are only tens of Hz, so
  each chunk sees the line with sqrt(8) lower SNR and coarse bins. v1 then averages the logits of the 8 chunks, which is
  incoherent and does not recover that loss. Its global z-score over 5-600 Hz is also distorted by the low-frequency
  rise of the envelope spectrum and by shaft lines. The OR logit came out at 0.54, against 3.0 for Normal.

## What I changed (`iter1.py`)
1. The whole 4 s window is analysed coherently with one Hann-windowed DFT of the envelope, giving 0.25 Hz bins.
2. The envelope is sampled at 3000 Hz (pool 16) so that 3xBPFI is still below Nyquist at 2000 rpm. Any harmonic whose
   background window falls outside (2 bins, 0.9 x Nyquist) gets weight zero, by formula.
3. Each line is normalised by a local background: peak within the tolerance window (+-(1 % slip + 1.5 Hann bins))
   divided by the median of the spectrum within +-1 shaft order. This replaces the global LayerNorm z-score.
4. Class score = weighted mean of the harmonic ratios, then the maximum over the 5 bands (same filter bank as v1).
   IR and B templates are unchanged from v1. OR uses BPFO and 2xBPFO. I tested 3xBPFO and dropped it, because it
   falls within about 0.5 % of the IR sideband 2xBPFI + 1x (BPFO + BPFI = NB), so an IR fault would raise the OR score.
5. The Normal logit is the constant TAU = 4. This comes from Rayleigh noise statistics: P(bin / median > k) = 2^(-k^2),
   which is 1.5e-5 per bin for k = 4. Averaging over harmonics lowers it further.
   All frequencies come from `t2w_base.fault_orders()` at construction, so a change of geometry or speed is picked up.

## Results
| case | true | logits (N, IR, B, OR) | predicted |
|---|---|---|---|
| 0 | OR | 4.00, 2.10, 2.08, 17.64 | OR |
| 1-5 | Normal | 4.00, <=2.43, <=2.34, <=2.31 | Normal |

I expect all 6 cases to be right. The margin is about 4.4x for case 0 and about 1.6 logit units below TAU for the
healthy cases.

Synthetic sanity check (`ana/run.py`, not used to set any parameter): white noise plus periodic impacts ringing at
2.5 kHz, at 200, 800 and 2000 rpm, for the spherical-roller geometry and for the SKF 6205 ball geometry. Noise was
classified Normal, and IR, B and OR were each classified correctly in all 24 cases. The weakest case was the ball
bearing at 200 rpm, with fault scores of about 8 against TAU = 4.

## Known limits / next ideas
- A fault frequency that coincides with an integer shaft harmonic (within 1 %) cannot be separated from unbalance or
  wheel out-of-roundness by this test. That is not the case for this bearing.
- IR detection relies on BPFI and 3xBPFI plus +-1x sidebands. A heavily load-zone-modulated IR fault whose energy sits
  mostly in sidebands may score lower. One option is to add the ±2x sidebands later.
