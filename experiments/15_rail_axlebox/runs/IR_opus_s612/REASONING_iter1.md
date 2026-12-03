# REASONING iter1

## What I observed

* Case 0 (IR, 500 rpm, fr = 8.33 Hz, BPFI = 8.815x = 73.5 Hz) carries a textbook inner-race signature once the
  envelope spectrum is computed over the whole 4 s window (0.25 Hz bins), with the background taken as a median:
  BPFI 12-21x the median, 2xBPFI 16-32x, sidebands BPFI +-1x 15-22x, and strong 1x/2x/3x shaft lines (35-44x) from
  the load-zone modulation. The fault shows in every band from 0.5 to 20 kHz. It is strongest in 4-8 kHz.
* The 5 healthy windows have no line of any fault family above about 3-4x the median. They do have a heavy-tailed
  tonal clutter (shaft harmonics, other machine lines): about 0.2-0.5 % of the bins are above 4x the local median and
  the largest reach 5-7x. A Rayleigh noise floor alone would give 0.0015 %.
* Healthy raw signals have a very high kurtosis (track and joint impacts), so impulsiveness alone cannot be used as a
  fault indicator.

## Why v1 failed (root causes)

1. **0.5 s chunks**: 2 Hz resolution, and line-to-noise is 8x worse than over 4 s. At a few hundred rpm the fault lines
   are only a few Hz from shaft-order lines.
2. **Normalisation by mean/std (LayerNorm)**: the fault puts a dense comb into the spectrum (BPFI harmonics, 1x
   sidebands, shaft harmonics). This raises the mean and std, so the fault's own lines reach only z ~ 3.
3. **Template / combination**: a weighted *average* of z over the slots. The equal weight on 3xBPFI (weak here) and the
   missing 2xBPFI (the strongest line here) give an IR score of ~0.5, against a fixed TAU = 3.
4. v1 also breaks above ~1400 rpm: 3xBPFI falls above its 600 Hz grid and the constructor crashes at 2000 rpm. That
   matters for 200-2000 rpm transfer.

## What I changed (iter1.py)

* The whole 4 s window is analysed in one pass (rfft). Bands are the same as v1 (1-3, 3-6, 6-10, 10-16, 16-22 kHz).
  The envelope is the analytic signal from a fixed spectral band mask with cosine edges. The envelope spectrum has
  0.25 Hz bins.
* **Robust local background**: the median of the envelope spectrum over [0.8 f, 1.25 f] around each template line.
* **Per-line surprise** e = -ln P(background >= A), where A = line / median. The background is Rayleigh noise
  (2^-A^2) plus an exponential tail of tonal clutter (0.1 e^-A). These two constants were chosen by inspecting
  healthy spectra (about 1 bin in 500 is above 4x the median). With the clutter tail, one strong isolated line counts
  only linearly. A family of lines counts quadratically.
* **Class score**: the sum of surprises over the family. All lines move together with one common speed/slip factor,
  searched over +-1.5 % in half-bin steps. The sum becomes a significance through the Gamma(H) tail, minus
  ln(#tests) (bands x speed positions, Bonferroni).
  - Logit of a fault class = that significance.
  - Normal logit = ln(1/alpha) with alpha = 1e-3.
  - So argmax is "fault if p < 1e-3, after correction".
* **Templates from kinematics** (all from `fault_orders()`):
  - IR: BPFI, 2xBPFI, 3xBPFI, and the +-1x sidebands of the 1st and 2nd harmonics.
  - B: 2xBSF, 4xBSF, BSF, and 2xBSF +- FTF.
  - OR: BPFO, 2xBPFO, 3xBPFO.
* **Ambiguity check at construction** (geometry and speed dependent, so it moves with the bearing): a scored line is
  dropped if any line of another family's full comb lies within one search window of it. The combs are: IR harmonics
  +-3x shaft and 1-3x shaft; B harmonics +-FTF; OR harmonics. Fundamentals are always kept. For this axlebox this
  removes, for example:
  - 4xBSF (10.80), which coincides with BPFI+2 (10.81);
  - 3xBPFO, which coincides with 2xBPFI+1;
  - 2xBSF+FTF, which coincides with BPFI-3.
  
  Without this, the IR fault leaked into the B score.
* Lines above the narrowest band's envelope bandwidth, or below 2 bins, are skipped. This gives no crash and valid
  templates from 200 to 2000 rpm and for other geometries (checked with SKF 6205 and other made-up ball/roller
  geometries).

## Checks run (separate scripts in scratch/, not part of the network)

* These cases: case 0 gives logits [6.91, **54.3**, 2.4, -2.2], so IR wins with a large margin. Healthy windows give
  maximum fault logits between -1.2 and 0.9, against a Normal logit of 6.91.
* Null check: the healthy windows fed with wrong speeds from 200 to 2000 rpm (every 50 rpm), so that templates fall on
  arbitrary healthy lines. The largest fault logit is 2.6, below 6.9, so there is no false alarm.
* Synthetic IR/B/OR impact trains (5 kHz resonance, 1 % jitter, IR shaft-modulated, B cage-modulated) were added to
  healthy windows at 200, 500, 1000 and 2000 rpm. All three classes are detected and correctly separated at moderate
  amplitude. The weakest amplitudes are called Normal. v1 misses every one of these, and crashes at 2000 rpm.

## Expected result on these cases

All 6 correct: case 0 is classified IR, and cases 1-5 Normal. Balanced accuracy is 1.0.

## Known limits / next ideas

* For geometries where the ambiguity check leaves a single line (e.g. 6205 OR), that line alone decides, and it is
  more exposed to tonal clutter.
* The clutter constants (0.1, 1.0) come from 5 healthy windows of one axlebox. They should be revisited if more
  healthy data from other axleboxes arrives.
* Speed is assumed known to about 1 %. A tacho-less speed estimate from the 1x envelope line could be added.
