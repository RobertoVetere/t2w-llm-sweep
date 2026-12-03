# REASONING iter1

## What I observed
- All 6 windows are at 500 rpm (fr = 8.33 Hz). BPFO = 6.185x = 51.54 Hz, BPFI = 73.5 Hz, 2xBSF = 45.0 Hz.
- Envelope spectrum of case 0 over the **whole 4 s** window (analysis/env.py): in the 1-3 kHz band the BPFO line is
  31x the spectral median, 2xBPFO 23x and 3xBPFO 15x; it stays clear (7-17x) up to 8 kHz. This is a textbook
  outer-race fault. No IR or B line (all ~1-3x).
- Healthy windows: BPFO/IR/B lines at 1-3.5x median. Their strongest deterministic content is at **integer shaft
  harmonics** (1x up to 6.7x median, also 3x = 25 Hz), i.e. wheel/axle effects, plus a few very large
  **non-periodic impacts** (time-signal kurtosis 35-65, band kurtosis up to 2700: rail joints / switches). The faulty
  window has a lower kurtosis (2.3) than the healthy ones, so impulsiveness alone would be a wrong cue.
- Why v1 missed it: v1 cuts the window into eight 0.5 s chunks. At 500 rpm a chunk holds 4 revolutions, its envelope
  spectrum has 2 Hz bins, the coherent gain of the fault line is sqrt(8) lower than over 4 s, BPFO (51.5 Hz) is only
  1.5 Hz from the 6x shaft harmonic (50 Hz), and the LayerNorm z-score uses mean/std that are inflated by the fault's
  own harmonics and by impacts. The chunk-averaged OR score was 0.53 against TAU = 3.
- Also found: v1 **crashes** above ~1360 rpm (3xBPFI leaves its 5-600 Hz grid -> empty slot), so it could not be
  moved to the 200-2000 rpm range anyway.

## What I changed (iter1.py)
1. One coherent envelope spectrum over the full 4 s window (0.25 Hz bins), instead of chunk averaging.
2. Envelope at 3000 Hz (pool 16) so every template line (3xBPFI+sidebands) stays below Nyquist up to 2000 rpm.
3. Normalisation by the **median** of the envelope spectrum over [0.5x, 1.2 x highest template order] (robust to the
   fault's own harmonics and to impact-induced broadband floors), instead of LayerNorm.
4. Template slots: tolerance = max(1 % of f0 (speed/slip), Hann main lobe +-2 bins). Bins within the main lobe of an
   integer shaft harmonic are masked (railway 1x harmonics are not bearing faults); a slot that would be empty is
   dropped with weight 0 instead of crashing.
5. OR template adds 3xBPFO (weight 0.5): stationary defect in the load zone -> unmodulated BPFO harmonic series.
   IR and B templates unchanged from v1.
6. 8 overlapping bands (1-22 kHz) instead of 5 adjacent ones; best band taken by max as in v1.
7. TAU = 4 on the harmonic-weighted peak/median ratio: for noise the envelope spectrum is ~Rayleigh,
   P(A > 4 x median) = exp(-ln2 x 16) = 1.5e-5 per bin, < 1 % false alarm over ~500 bins searched for one harmonic,
   much less for the weighted mean of several harmonics.

All weights come from bandpass formulas, one-hot bin selection from `fault_orders()` and rpm, and the stated constants.
No fitting, nothing from the cases in the weights.

## Results on the cases (analysis/run.py)
| case | true | logits [N, IR, B, OR] | predicted |
|---|---|---|---|
| 0 | OR | [4.00, 2.17, 1.76, 24.41] | OR |
| 1 | N | [4.00, 2.07, 1.99, 2.35] | N |
| 2 | N | [4.00, 2.77, 2.44, 2.71] | N |
| 3 | N | [4.00, 2.13, 2.19, 2.35] | N |
| 4 | N | [4.00, 2.29, 2.06, 2.19] | N |
| 5 | N | [4.00, 2.55, 2.00, 2.16] | N |

Expected: 6/6 (balanced accuracy 1.0). Margin: fault 24.4 vs TAU 4; highest healthy score 2.77.

## IR / B preservation (synthetic check only, analysis/synth.py, not used to set anything)
Impacts ringing a 3.5 kHz resonance at BPFI (1x-modulated), 2xBSF (FTF-modulated) or BPFO with 1 % jitter, plus
white noise, 1x wheel impacts and three large random rail impacts, at 200-2000 rpm and impact amplitudes 0.5/1/2
(noise std 1): iter1 never false-alarms on healthy and detects every class at amplitude >= 1 (and at 0.5 from
700 rpm up); v1 misses many of them at amplitude 1 and is unusable above ~1360 rpm. Same with SKF 6205 ball geometry,
apart from the weakest B/OR at 200-400 rpm.

## Risks / next
- 1 % speed tolerance assumes a good rpm signal; if rpm is derived from train speed with a worn-wheel diameter
  error (up to ~5-9 %) the lines leave the slots. A speed refinement from the 1x shaft harmonics would fix this.
- Large tolerance windows at high rpm (up to ~50 bins) raise the noise floor of the statistic to ~2.5; still under 4.
