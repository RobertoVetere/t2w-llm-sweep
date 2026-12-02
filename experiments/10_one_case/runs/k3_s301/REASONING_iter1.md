# REASONING iter1

## What I observed (analysis scripts an1-an5.py, test1-3.py in this directory)
- Ball-fault windows show **no clean BSF / 2xBSF lines** in the envelope spectrum (in any band). Their envelope
  spectra are instead raised and "grassy": many z~3-5 peaks at non-fault frequencies. Note that BSF-FTF
  (1.959 orders) is indistinguishable from 2x shaft (2.0 orders) at 2 Hz resolution, so sideband hunting is not usable.
- Healthy windows: envelope modulation is almost entirely **shaft-synchronous** (a very strong 4x shaft line,
  ~115 Hz, z~11 in 3-10 kHz, plus 1x/2x in 1-3 kHz). After removing shaft harmonics, their envelope looks like that
  of Gaussian noise.
- Ball windows: 4-30x more energy in 1-6 kHz, and the envelope modulation **not** at shaft harmonics or race lines is
  1.6-3.6x that of Gaussian noise (healthy: 0.93-1.14).
- v1 missed B because its B template only looks for lines. Window 2 was called OR because the flatter envelope spectrum
  lets a random 103/206 Hz peak reach OR=3.07, just above TAU=3. On pure Gaussian noise the OR template (only 2
  harmonics) already reaches ~3.1 (max over 200 windows), so 3.07 is at the noise ceiling.

## What I changed (`iter1.py`, class `Net(rpm)` wraps v1 `HandNet` unchanged)
1. **Residual envelope modulation index per band**: rms of the envelope spectrum (v1's own Fourier layer) over bins
   that are *not* within (1% + Hann main-lobe half-width 2/T = 4 Hz) of: k x shaft, k x BPFO, k x BPFI, k x BPFI +- shaft
   (all from `fault_orders()`), divided by the envelope mean -> scale invariant. Implemented as a fixed mask `Linear`.
2. **Gaussian reference**: the same index computed in the constructor on seeded white noise passed through the same
   filters; the feature is the ratio to it (1.0 = stationary noise). No case data involved.
3. Bands more than 20 dB below the strongest band do not vote (sensor/ADC-noise dominated; healthy bands 4-5 had
   ratio up to 1.5 for that reason).
4. **Ball logit** = max(v1 B score, TAU + min(s - 1.3, 0.5)). Threshold 1.3 ~ 5 sigma above the Gaussian null of the
   max-over-bands statistic. Cap 0.5 so that a race template clearly above the noise ceiling (> 3.5) still wins: the
   IR/OR logits and Normal are untouched.

## IR / OR preservation (reasoned + synthetic checks)
- Race-fault lines and their main lobes are removed from the residual, so a race fault with realistic slip (1-2%
  random spacing) does not raise the ball feature. Synthetic impulse-train tests (resonance 3.3 kHz, IR with shaft
  amplitude modulation, OR fixed) at 0.5-3% jitter and many amplitudes: iter1 decision == v1 decision in every case.
- Known risk: with unrealistically large timing jitter (5%) a weak IR (v1 score 3.0-3.5) can flip to B. Also any
  weak race detection (score 3.0-3.5) coexisting with strong unexplained modulation will now be called B.
- Healthy machines: Gaussian-noise windows and synthetic healthy signals stay Normal (s ~1.0-1.2).

## Expected result on these 8 cases
All 8 correct: B windows 0,1,2 -> B (logits 3.50 / 3.50 / 3.32 vs Normal 3.00, OR 3.07 in window 2);
Normal windows 3-7 -> Normal (B logit 2.63-2.84 < 3). Smallest margins: window 2 (B 3.32 vs OR 3.07) and window 6
(s = 1.14 vs threshold 1.3).
