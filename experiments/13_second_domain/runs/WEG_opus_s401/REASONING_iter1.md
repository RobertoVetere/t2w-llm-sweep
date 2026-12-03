# REASONING iter1 — WEG 1 hp, 2-pole, 60 Hz, phase A only, 1 s windows

## What I observed (analysis scripts in `an/`, not part of the network)

1. **All 6 windows were classified SE, because of a resolution problem.** For P = 1 the SE line f + f_r = 2f − s·f lies only
   s·f ≈ 1.3–3 Hz below the 2nd harmonic. The 2nd harmonic is strong in this motor (−15 to −22 dB). With a 1 s window the
   Kaiser main lobe is ±3.2 Hz, so the SE search band (f_r from f(1−s_max) up to f) took in the 2nd harmonic and read it
   as an eccentricity line, with SE logits of +2.4 to +3.0. The report's "peaks" at 57.62 / 62.38 Hz are just the edges
   of the fundamental's main lobe (the spectrum falls to −50 dB at ±2.9 Hz). They are not real lines.
2. **The broadband noise is high.** The noise floor is about −44 to −49 dB per 1 Hz bin relative to the fundamental,
   measured on the Hann spectrum after subtracting the fundamental. Around the carrier the floor also rises into a
   coloured skirt, made by load-torque noise from the alternator modulating the current. Healthy windows show noise bumps of
   −38 to −42 dB inside the BRB search band, so the absolute −45 dB threshold does not separate the classes. The floor gate
   is the test that decides.
3. **The BRB window has a sideband pair**, but it is weak. On the fundamental-subtracted spectrum there is a lower line of
   −35 dB at Δ ≈ 4.0–4.3 Hz and an upper line of −36 dB at Δ ≈ 3–3.5 Hz. These agree within one resolution cell
   (1/T = 1 Hz). That gives s ≈ 0.035, which is plausible for the motor's real load. In the healthy windows the largest
   bumps have no partner at the same offset. Their pair levels (L+U)/2 are −40 to −45 dB, against −35.5 dB for the
   BRB window. Measured against each window's local floor, the BRB pair is 7.5 dB above it and the worst healthy window
   (case 5) is 5.0 dB above it.
4. Case 0 also has much stronger 3rd and 5th harmonics than the healthy windows (supply or recording conditions). There is
   no BRB physics behind this, so I did not use it.

## What I changed (tagged `[iter1]` in `iter1.py`)

### SE: the line must not collide with a supply harmonic
- The f + f_r candidates that lie within the resolution `RES_BINS/T` of any harmonic k·f (k ≥ 2) are now excluded.
  This uses the same resolution test that the network already applies against the fundamental and against DC. It only
  matters for P = 1 (f + f_r = 2f − s·f). For P ≥ 2, f + f_r ≤ ~1.5 f and the rule never triggers. When every
  candidate collides, the logit is `NO_INFO`.

### BRB: better use of the 1 s window
- **Residual spectrum.** I subtract the fundamental phasor c·e^{j2πf₀t} (c is the Kaiser DTFT at the interpolated f₀
  divided by Σw, i.e. a matched filter, not a fit). Then I take a Hann spectrum of the residual. With the carrier removed,
  the sideband search can start at 2.5/T, which is the Hann main-lobe half width plus half a bin, instead of 3.68/T. At
  1 s this reaches 2·s·f down to 2.5 Hz, which covers half-load slip of 2-pole 60 Hz machines.
- **Pair score.** The score is now (L + U*)/2 in dB, the geometric mean of the two amplitudes. U* is the upper line maxed
  over ±1/T, because the slip wanders and the two lines only share their offset within one resolution cell. A BRB always
  produces both lines, while noise rarely produces two lines at the same offset. The lower-line threshold of −45 dB maps
  to a pair threshold of −47.5 dB, taking the middle of the usual 0–10 dB upper-line deficit (5 dB).
- **Local floor.** The floor is the median of the residual dB spectrum over 2.5/T ≤ |f′−f| ≤ min(4·Δ_hi, f/2). It is read
  next to the search band because the near-carrier skirt is coloured. The BRB lines fill far less than half of this band,
  so they do not move the median.
- **Noise gate from a formula (replaces the fixed 10 dB).** Noise amplitudes are Rayleigh, so E = |X|²/2σ² ~ Exp(1). For a
  pair to lie x dB above the median floor requires E_L·E_U > (ln 2)²·10^{x/5}, and
  P(E_L·E_U > q) = 2√q·K₁(2√q). The search makes M_eff = 3·(Δ_hi − Δ_lo)·T trials (independent lower positions times the
  3 bins of the ±1/T upper window). I set P_FA = 5 % per window and split it over the trials (Bonferroni), then solve for
  x by bisection. The result is 7.0 dB at T = 1 s and 7.9 dB at T = 4 s.
  A separate white-noise Monte Carlo of the same pipeline gives 7.0 and 8.0 dB. Because the gate follows the window
  length and the search width, it carries over unchanged to other motors.
- Every frequency still comes from f₀ (measured), P and rated_slip. Amplitudes are always relative to the fundamental,
  so the unit does not matter. One phase is enough, and with three phases the same code runs on the space vector.

## Result on the 6 cases (logits H, BRB, VU, SE)

| case | true | BRB margin | SE logit | predicted |
|---|---|---|---|---|
| 0 | BRB | +0.5 dB (logit +0.08) | −2.8 | **BRB** |
| 1 | H | −3.4 dB | −1.7 | H |
| 2 | H | −3.4 dB | −2.2 | H |
| 3 | H | −5.5 dB | −1.9 | H |
| 4 | H | −4.0 dB | −1.1 | H |
| 5 | H | −1.9 dB | −2.3 | H |

I expect all 6 to be right (balanced accuracy 1.0). **Caveat: case 0 is only a marginal detection**, 0.5 dB above the
noise gate. With 1 s of single-phase data at this noise level, a one-bar fault is close to the detection limit, and I did
not move the gate to make this case pass with more room.

## Checks for preservation (synthetic signals in `an/synth.py`: 3-phase/1-phase, 1–4 s, 30/50/60 Hz, P = 1–4)
- Healthy, BRB, VU and SE are still classified as before in every configuration. The BRB logits stay within ±0.5 of the
  base. VU is untouched.
- BRB with 2·s·f below 3.68/T (4-pole, 1 s, s = 2 %) is now detected. The base missed it.
- On noise-limited healthy windows (white noise at −42 dB per bin, 1 s), the measured false-alarm rate is about 8 %, against
  5 % by design. The likely reason is that the formula ignores the error in estimating the floor. At 4 s it is about 6 %.
  The base had about 0–3 % but detected only about 20 % of −36 dB faults at that noise level (iter1: 25–40 %).
- SE on a P = 1, 1 s window still fires for a real f ± f_r line once s·f exceeds the resolution. When the line collides
  with 2f it now returns no information instead of a false alarm.

## Open points for the next iteration
- The false-alarm rate on noise-limited windows is 1.5× the design value. A correction for the uncertainty of the median
  floor (about 55 independent bins at 1 s) would fix it, but it would also remove case 0's 0.5 dB margin.
- For P = 1 the mixed-eccentricity line f − 2f_r folds onto (1−2s)f, so it cannot be told apart from BRB in a 2-pole
  machine.
