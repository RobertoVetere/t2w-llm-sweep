# REASONING iter1: WEG 1 hp, 2 poles, 60 Hz, phase A only, 1 s windows

## What I observed (analysis scripts in `ana/`, not used by the network)

1. **Every case was called SE, and the cause was the 2nd harmonic, not eccentricity.** For P = 1 the SE search covers
   f_r in [f(1 - s_max), f], so the upper line f + f_r = (2 - s) f lands within s·f ≈ 1-4 Hz of 2f. In a
   1 s window the resolution is about 3.7 Hz, so the detector read the 2nd supply harmonic (-15 to -22 dB re
   fundamental, present in all 6 cases) as an eccentricity line. The lower line f - f_r = s·f was already rejected
   because it sits too close to DC. The upper line had no matching check against the supply harmonics.
2. **The v1 BRB detector could not see the fault.** At 50 % alternator load, s ≈ 0.5·0.042 → 2sf ≈ 2.5-4 Hz.
   The v1 detector only reads offsets ≥ RES_BINS/T = 3.7 Hz, because the Kaiser-70 dB main lobe of the
   fundamental covers everything closer. What it did read at 3.7-7.6 Hz was the rig's broadband modulation noise.
   Its BRB logits were -0.2 to -1.6 for the healthy cases and -0.55 for the BRB case, so it did not separate them.
3. **Complex demodulation shows the fault.** I moved the fundamental to DC and removed it exactly by
   taking u = ln|z| + jφ with the means removed. In the BRB case the lower sideband region 2-4.5 Hz
   sits at about -37 dB and the upper side at -48 to -57 dB, which is strongly asymmetric. The healthy cases reach the
   same level in a few places (case 4: -38.5 dB at 7.4 Hz and -37 dB on the upper side at 5.5 Hz; case 5:
   -40.7 dB at 3 Hz), but always as roughly **symmetric** pairs: L ≈ U at the same offset. That is the signature of
   load/supply oscillation from the alternator rig, not of a broken bar. The broadband modulation floor of this rig is
   high (median -46 to -51 dB per 1 Hz bin). So a plain level threshold, or a level-above-floor test,
   cannot separate the cases (case 5 is 10 dB above its floor, and the BRB case is 9 dB above its floor).

## What I changed

### SE (`se_logit`)
- I added `up_ok`: the upper line f + f_r must be at least RES_BINS/T from the nearest supply harmonic k·f. This is the same
  resolvability rule v1 already used for the lower line against DC. If neither line is resolvable at an offset,
  that offset carries no information. Nothing changes for P ≥ 2 at 50/60 Hz, because f + f_r is far from 2f there.
  For P = 1 the detector now needs s·f ≥ one resolution lobe (longer windows or higher slip).

### BRB (`modulation_spectrum`, `brb_logit`)
- **Carrier-free modulation spectrum.** x (or the space vector for C = 3) is multiplied by exp(-j2πf0t). It then goes
  through two moving averages, each exactly one supply period long (fractional length handled by linear interpolation of the running sum). These have a double
  null at every multiple of f0: they remove the mirror image, the negative sequence and all harmonics, whatever their size. Then
  u = (ln|z| - mean) + j(φ - mean). φ is built from per-sample phase increments with their mean removed. That
  removes the f0 estimation error by averaging, not by fitting, and leaves no ramp. A stator line at f0 + d
  with relative amplitude a/A1 becomes a line at +d with amplitude a/A1, on the same dB scale as v1. The boxcar droop
  sinc(d/f0)² is divided out.
- **Hann window** on u. No dominant line is left, so the ±2-bin main lobe is enough. The lowest readable offset becomes
  (2 + 0.5)/T, the same "main lobe + half bin" rule as v1, instead of 3.7/T. The upper limit 2·s_max·f and the
  f_r guard are unchanged.
- **Indicator D = |L| - |U|** (linear amplitude, at the same offset): the part of the lower sideband that a
  symmetric modulation cannot explain. Load-torque and supply-amplitude oscillations give equal-magnitude
  pairs. A broken bar gives a lower line with a weaker, speed-ripple-generated upper partner.
- **Threshold on D = -51 dB.** I kept v1's physical level for the lower line (-45 dB, one bar of 60) and converted it
  for a typical upper/lower ratio of 6 dB. That is the middle of v1's 0-12 dB allowance: -45 + 20·log10(1 - 0.5) = -51 dB.
  Synthetic tests show BRB sensitivity equal to or better than v1 (a -40 dB BRB: logit 0.83 → 1.10; a -42 dB BRB at 15 Hz: 0.49 → 0.76).
- **Floor gate on the asymmetry.** The floor is the median of |(|L| - |U|)| over offsets res..f0/2, which is the asymmetry of this
  rig's modulation noise. The gate is 20·log10(√(2 ln M)/0.6745) + 1.8 dB. That is the expected maximum of M Gaussian samples
  over their median absolute value, plus v1's 1.8 dB safety margin (v1's 10 dB is the same rule for Rayleigh noise with M ≈ 100).
  M is the number of Fourier bins searched (≈ 4.8 here, giving 10.2 dB).
- VU is unchanged. Healthy stays the constant 0. Every frequency still comes from f0, P and rated_slip.

## Expected result on these cases

| case | true | BRB logit | SE logit | predicted |
|---|---|---|---|---|
| 0 | BRB | +0.24 | -1.67 | BRB |
| 1 | H | -3.37 | -1.75 | H |
| 2 | H | -1.35 | -1.97 | H |
| 3 | H | -1.28 | -1.86 | H |
| 4 | H | -0.90 | -1.69 | H |
| 5 | H | -0.50 | -3.18 | H |

All 6 are expected to be correct (balanced accuracy 1.0). **The BRB case passes narrowly:** its D (-39.5 dB) is 11.6 dB
above the rig's asymmetry floor, against a gate of 10.2 dB. It stays BRB when the window is cropped by up to 200
samples at the end, or by 100 at the start. Cropping 200 samples at the start gives -0.12 (Healthy). The healthy cases are
1.4-5.4 dB below the gate. The SE logits are now all clearly negative.

## Behaviour on other motors (synthetic checks, `ana/synth.py`)
- Three-phase 4 s healthy, VU 3 %, SE (P = 2 and P = 1, 3-phase and 1-phase), negative phase sequence, amplitude
  scaling: same decisions as v1.
- A healthy 1-phase P = 1 window with a -18 dB 2nd harmonic is now Healthy (v1 said SE).
- A symmetric 7.3 Hz load modulation at -38 dB is now Healthy (v1 said BRB).
- Known limitation: a broken bar whose upper sideband is as strong as the lower one (very low inertia) gives D ≈ 0. It can no
  longer be told apart from a load oscillation from one window. v1 could not tell them apart either, but called both BRB.
