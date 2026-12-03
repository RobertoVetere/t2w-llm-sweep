# Iteration 1: reasoning

## What I saw
- Every case runs at 500 rpm, so fr = 8.33 Hz, BPFO = 6.185 x fr = 51.5 Hz, BPFI = 73.5 Hz, 2xBSF = 45.0 Hz.
- Envelope spectrum of the **whole 4 s window** (`an/env.py`), with each fault line given as max(+-1 %) / median of 2-200 Hz:
  case 0 (OR) has BPFO, 2xBPFO and 3xBPFO at **12, 23 and 15 x median** in the 2-15 kHz band (up to 25x in 4-8 kHz),
  in every band from 0.5 to 16 kHz. In the 5 healthy windows no bearing line is above ~3x median. IR and B lines in case 0 stay
  around 1.5x (no cross-talk). So the fault signature is clear. The network missed it.
- Time-domain kurtosis is useless here. The healthy windows have kurtosis 12-53 (track and joint shocks), while the OR window has 5.5.
  Any impulsiveness-based detector would point the wrong way.
- The 3x-shaft line (25 Hz) shows up in healthy cases 3, 4 and 5. Integer shaft orders are not bearing lines.

## Why v1 failed
1. **0.5 s chunks.** With a Hann window, the resolution is about 2 Hz and the main lobe is +-4 Hz. At 500 rpm, BPFO (51.5 Hz) sits
   1.5 Hz from 6x shaft (50 Hz). Each chunk holds only about 25 impacts, so the line barely rises above the noise of the chunk. Low axle speeds need
   long windows.
2. **Global z-score** over 5-600 Hz. The std is inflated by the fault's own harmonics and by the 1/f slope of the
   envelope spectrum, so a peak at 12x the median reached a z-score below 3 (OR logit 0.24 against Normal 3.0).
3. The envelope rate of 1500 Hz (Nyquist 750 Hz) is too low for 3x BPFI at 2000 rpm (about 880 Hz) on other axleboxes.

## What changed (`iter1.py`)
- The envelope spectrum is computed once over the full 4 s window: the same band-pass bank, |.| and AvgPool (now /16, envelope at
  3 kHz), then a fixed DFT (rfft magnitude) with a Hann window. The resolution is 0.25 Hz.
- **Per-line peak-to-local-floor ratio.** The peak is the max over +-1 % of f0 (roller slip), and never narrower than 1 bin. The floor is the median of
  +-15 % of f0 (at least 3 Hz). The median is robust to the fault's own other lines, and the window is narrow enough to ignore the 1/f slope.
- Bins at exact integer shaft orders (+-half a bin) are excluded from the peak windows, because those lines come from the wheel or shaft, not the bearing.
- **Noise-referenced score.** With Rayleigh noise, P(|X| > R x median) = 2^(-R^2). The median of the max of n bins is
  R_n = sqrt(log2(n/ln2)). R_n goes into the bias of the harmonic layer, so the class score is the weighted mean *excess*
  over pure noise. This keeps the score independent of speed: n is 5 bins at 500 rpm and about 50 at 2000 rpm. Without it, healthy
  scores rose from about 2.0 to 2.7 between 500 and 2000 rpm.
- TAU = 1 (Normal logit). For the worst window, a single noise line exceeds R_n + 1 with probability about 1 %. A class needs the
  weighted mean of 3-4 lines to exceed it.
- Templates (all orders from `fault_orders()`):
  - OR: BPFO, 2x and 3x, with equal weights.
  - IR: BPFI and 2xBPFI at weight 1, BPFI+-1x at 0.5.
  - B: 2xBSF and 4xBSF at weight 1, BSF at 0.5.
  The best of 5 resonance bands is kept, as in v1.

## Checks
- These cases (`an/run.py`), logits [N, IR, B, OR]:
  - case 0: [1, 0.47, 0.04, **14.9**], so OR.
  - Healthy cases 1-5: fault scores between -0.03 and 0.72, all below 1, so Normal.
- Healthy windows evaluated at wrong speeds (200-2000 rpm): fault scores stay at or below 0.8, which means no false alarms from the noise
  model at any speed.
- Synthetic IR (BPFI impacts, 1x modulation), B (2xBSF) and OR (BPFO) impulse trains added to healthy case 1, at
  200, 500, 1200 and 2000 rpm (`an/synth.py`): each is classified as its own class with no cross-confusion. At lower amplitudes the result
  degrades to Normal, not to a wrong fault.

## Expected result on these 6 cases
All 6 correct: case 0 is OR and cases 1-5 are Normal (balanced accuracy 1.0).

## Known limitations
- A window measured at the wrong speed can make a strong tonal family match another template. For example, the OR case read as if at 350 rpm looks like IR,
  because BPFI x 350 = BPFO x 500. This is inherent to speed input.
- TAU assumes Rayleigh-like noise. Strong tonal machinery lines that land within 1 % of a fault line would still count.
