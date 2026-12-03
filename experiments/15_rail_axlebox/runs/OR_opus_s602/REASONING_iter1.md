# REASONING iter1

## What I observed
- **Case 0's OR signature is strong; v1 just couldn't see it.** I took the envelope spectrum of the full 4 s window (scripts `an1.py`, ad hoc). In the 1–3 kHz band, the lines at BPFO, 2xBPFO and 3xBPFO (51.3, 103, 154 Hz at 500 rpm) stand at **31x, 18x and 14x** the median floor. In the 2–6 kHz band they are 16x, 13x and 12x. In the five healthy windows the same lines stay between 1.3x and 3.3x. The line sits at 6.15 orders against a kinematic 6.185, which is about 0.6 % slip, as expected for a loaded roller set.
- **Root cause of the miss: a scale bug in v1's normalisation, not the physics.** v1's "z-score" is `LayerNorm(eps=1e-5)`. On this accelerometer the signal RMS is about 0.004, so the envelope-spectrum variance is about 1e-8, far below eps. The layer therefore divides by about sqrt(eps) instead of by the spectrum's standard deviation. Its output becomes a raw amplitude near 0.5, compared against TAU = 3. v1 was written for data about 100x larger, where eps did not matter.
- **v1 has a second weakness: short chunks.** The 0.5 s chunks give 2 Hz resolution, and averaging logits does not average the envelope noise the way a longer DFT does.
- **v1 has a latent third bug.** Its envelope grid stops at 600 Hz. For this 15-roller bearing, 3xBPFI goes above 600 Hz from about 1360 rpm upwards, and `HandNet` then crashes (empty slot index). I reproduced this at 1500 rpm. This matters because the network will be moved to speeds up to 2000 rpm.
- **The healthy windows contain large isolated transients** (kurtosis up to 4000 in the high bands; these are probably track or joint impacts). They are not periodic, so they only raise the floor of the envelope spectrum evenly. A median-based floor handles them.

## What I changed (`iter1.py`)
1. **Whole 4 s window, one envelope spectrum.** This gives 0.25 Hz bins and lowers the floor variance. The envelope is sampled at 3 kHz (`POOL=16`), so that 3xBPFI of any target bearing stays below Nyquist up to 2000 rpm.
2. **Scale-free background.** Each template line's peak (the max over its tolerance bins) is divided by the **local median** of the envelope spectrum within ±1.5 shaft orders. That window is never narrower than 64 bins per side, so the median stays stable at 200 rpm. The ratio does not depend on sensor gain or units.
3. **The statistic carries its own false-alarm meaning.**
   - Under noise the bins are Rayleigh distributed, so P(|S| > t·median) = 2^(−t²).
   - Taking the max over n bins multiplies that probability by n.
   - The line statistic is therefore **z = t² − log2(n)**, in bits of surprise. Its null distribution does not depend on rpm or on how wide the tolerance window is.
   - The class score is v1's weighted mean of z over the template lines.
   - **TAU = 8 bits.** For a 2-line class, P ≈ 2e-4 per test, or about 0.3 % per window over 5 bands x 3 classes.
4. **Kept from v1:** the five bands, the harmonic templates (chosen not to overlap between classes), Normal as a constant logit, and the max over bands.
   - Tolerance is 1.5 % slip plus one bin.
   - Every frequency comes from `t2w_base.fault_orders()`, and every constant has its physical argument in a comment.

## Checks
- **The six cases, at 500 rpm.** Logits (Normal, IR, B, OR):
  - Case 0: [8, 1.2, 2.5, **635**], so OR.
  - Healthy cases 1–5: the highest fault logit is 3.4, against Normal = 8, so all five are Normal.
- **White-noise sanity check, 128 windows per speed.**
  - The fraction of windows above 8 bits was 0.8 % at 200 and 300 rpm, and 0 at 500, 1000 and 2000 rpm. This is in line with the Rayleigh argument.
  - With the raw-ratio statistic I tried first, healthy and noise windows reached about 3.0 against a threshold of 3. That is why I moved to the bits statistic, which corrects for how many bins are searched.
- **Synthetic IR, B and OR impulse trains** (`synth_test.py`): 1 % slip, shaft or cage modulation, and the 15-roller, 9-ball and 14-roller geometries at 200, 600 and 1800 rpm. All 27 were classified correctly.
  - At a weak SNR (0.12, 15-roller bearing, 300 rpm), iter1 found IR, B and OR. v1 called all three Normal, and crashed at 1500 rpm.

## Expected result on these cases
All 6 correct: case 0 as OR and cases 1–5 as Normal, for a balanced accuracy of 1.0. IR and B behaviour should be preserved or improved for the same reasons, but there are no real IR or B cases to confirm it.

## Known limitations
- **Integer shaft harmonics near BPFO at very low speed.** At 200 rpm, 6x shaft sits 0.62 Hz from BPFO and the tolerance is ±0.56 Hz, so only Hann sidelobe leakage separates them.
- **Wrong rpm input.** If a fault window is analysed with the wrong rpm, coincident harmonics can light up other classes.
