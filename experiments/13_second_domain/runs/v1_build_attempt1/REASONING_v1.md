# REASONING_v1: a fault detector built from motor physics, with no training

`current_v1.py` contains `Net(machine)`. No parameter is learned. Every number comes from a formula or a
physical argument, and that argument is also written as a comment next to the number in the code.

## 0. Output convention
- Healthy logit = 0, a constant.
- Each fault logit = `(metric_dB - threshold_dB) / 3 dB`, clipped to ±50.
  - The 3 dB scale is half of one 6 dB MCSA severity class. A metric one full class above its threshold therefore gives
    logit +2.
- A fault wins only when its metric is above its physical threshold and has the largest normalised excess.
- When a detector cannot exist (VU with C = 1), its logit is −100. That is below the clip, so it can never win.

## 1. Shared features (`_features`, used by every detector)
1. **Scale invariance.** The mean is removed. Every later quantity is a ratio to the fundamental amplitude of the same
   channel, so a gain on `x` has no effect. Tested: logits change by less than 2e-6 for gains of 1e5 and 1e-4.
2. **Fundamental frequency f (unknown, 15 to 60 Hz).**
   - Coarse step: the peak of the Hann-windowed, 8× zero-padded spectrum, summed over channels, inside 10 to 75 Hz.
     This is the inverter range plus margin. The band excludes DC drift and the 180 Hz 3rd harmonic.
   - Refinement: 5 zoom-DTFT passes, each with 21 points and a span 10× smaller than the last. The final precision is
     better than 1e-5 Hz.
   - Why this precision: subtracting a sinusoid that is wrong by δf leaves a residual of about 2πδfT/√3. That has to
     stay below −90 dB.
3. **Fundamental phasor per channel.** This is a windowed projection on cos/sin at f, using the 2×2 normal equations
   inverted in closed form. It is parameter estimation of the signal, not fitting of network weights.
4. **Residual spectrum.**
   - The fundamental is subtracted in the time domain. Without this, its Hann leakage would hide sidebands only 1 to
     2 Hz away, which is where the 2sf sidebands sit.
   - The residual spectrum is normalised so that a line of amplitude A reads A, and then divided by the fundamental
     amplitude.
5. **Noise floor.** The median of that relative spectrum over 0.2f to 3.5f.
   - In a noise-only bin the amplitude follows a Rayleigh distribution, with median 1.18σ.
   - The maximum over the roughly 100 independent bins of a search is expected near √(2 ln 100)σ = 3σ.
   - So (3 × median)² is subtracted in power from each line. That is about 3.5σ, with a false-alarm rate of 0.2 % per
     bin.
6. **Line test (`_lookup`).**
   - A value counts only if it is not smaller than the spectrum 1/T Hz on either side of it. A true sinusoid passes,
     because its Hann neighbours are 6 dB lower.
   - The skirt of a closer and stronger component fails, because it falls monotonically. Examples are slow load or
     supply fluctuations that modulate the fundamental.
   - In synthetic tests this removed most healthy→BRB false alarms on long windows.
7. **Masks.** DC, f, 2f and 3f are masked within ±2 bins, because a Hann main lobe is exactly ±2 bins wide.
   - If only one side of a sideband pair is masked, the other side is doubled, since the pair is assumed symmetric.
8. **Slip range.**
   - With V/f inverter control the slip frequency s·f stays close to s_r·f_rated whatever f is.
   - The upper bound is therefore s·f ≤ 2 · s_r · 60 Hz. The factor 2 covers overload, since slip is proportional to
     torque. 60 Hz is the larger grid frequency. The bound is also capped at s ≤ 0.5, because beyond that the motor is
     at pull-out, not in steady running.
   - The given `rated_slip` is used only to set these search ranges. It is never treated as the true slip.

## 2. BRB detector (inside `# >>> BRB` … `# <<< BRB`, works from phase A alone)
**Physics.**
- A broken bar makes the rotor cage asymmetric. The rotor MMF then has a backward component at −sf in rotor
  coordinates, which shows up in the stator current at **(1−2s)f**.
- The torque and speed ripple at 2sf create the twin line at **(1+2s)f**. How large the upper line is depends on
  inertia.
- Bellini et al.: the **sum** of the two lines does not depend on inertia, and is approximately
  (I_L+I_U)/I_f ≈ sin α / (2P(π−α)), with α = 2πP·n_b/R.

**Metric.**
- The search covers d = 2sf on a 512-point grid.
- For each d, the line amplitudes at f−d and f+d (with floor correction and the line test) are added, then averaged
  over the available channels (1 or 3). The metric is the maximum over d.

**Threshold −45 dB on (I_L+I_U)/I_f.**
- One broken bar in a large cage (R = 60, P = 2) gives 0.0178, which is −35 dB.
- Inter-bar currents in real cages attenuate this by up to about 10 dB, so −45 dB still catches one bar.
- A healthy cage is below −50 dB. In the classic MCSA tables, a lower sideband more than 54 dB below the fundamental
  means a good rotor, and adding the upper sideband raises the sum by at most 6 dB.

**Search range.**
- Lower bound on d: the larger of two limits.
  - 2/T, the resolution set by the Hann main lobe.
  - 2 · (1/3) · s_r · 50 Hz. The sideband current is proportional to rotor current, which is proportional to load. MCSA
    rotor tests need at least about 1/3 of rated load. 50 Hz is the smaller grid frequency, so the bound is never too
    strict. This bound also keeps the search out of the band below about 1 Hz, where slow load and supply fluctuations
    live.
- Upper bound on d: the smallest of three limits.
  - 2·s_max·f.
  - 0.8 × the smallest eccentricity offset f(1−s_max)/P, so the BRB and SE detectors never read the same line.
  - 0.5f.

## 3. VU detector (three phases only)
**Physics.**
- A negative-sequence voltage V2 drives a negative-sequence current I2 = V2/Z_neg.
- Z_neg is close to the locked-rotor impedance, about 1/k_lr per unit, with k_lr ≈ 6 for NEMA design B or IEC N.
- So the current unbalance CUF = I2/I1 = VUF · k_lr / I1_pu. I1 runs from about 0.35 pu (no load) to 1 pu (full load),
  which puts CUF at 6 to 17 times VUF.

**Metric.**
- Fortescue decomposition of the three fundamental phasors, A, B, C.
- CUF = min(|I1|,|I2|)/max. Taking the min/max makes the result independent of the phase rotation of the wiring.

**Threshold CUF = 10 %.**
- This corresponds to VUF = 1 % (the NEMA MG-1 derating limit) times the geometric mean of the 6 to 17 factor, which is
  about 10.
- Healthy machines show 1 to 3 % from winding asymmetry.

**C = 1.** No sequence quantities exist, so the logit is −100.

## 4. SE detector (works with C = 1 and C = 3)
**Physics.**
- Static eccentricity is a fixed-in-space air-gap permeance wave.
- Pure static eccentricity in a series-connected winding mainly changes the rotor-slot harmonics. Using those needs the
  bar count, which is unknown.
- Every real rotor also has an inherent dynamic eccentricity δ_d of about 5 %, from bearing clearance and runout.
- The permeance 1/(g0(1 − δ_s cos θ − δ_d cos(θ−ω_r t))) has a cross term δ_s·δ_d, which produces current lines at
  **f ± f_r**, with f_r = f(1−s)/P. Their relative amplitude is about δ_s·δ_d/2.
- These lines are present in **any single phase**. That is the physical reason the SE logit stays active when C = 1.

**Metric.** The search runs over s ∈ [0, s_max]. The metric is the maximum of the channel-averaged sum of the lines at
f ± f_r.

**Threshold −46 dB.**
- The alarm level is δ_s = 20 % of the gap, twice the usual 10 % manufacturing tolerance. With δ_d = 5 % that gives
  0.2·0.05/2 = 5e-3, which is −46 dB.
- A healthy rotor with δ_s = 5 % sits at −58 dB.

## 5. Synthetic verification (`synth_test.py`, `check_rules.py`; signals built from formulas)
**Signal set.**
- Randomised conditions: f from 15 to 60 Hz, P from 1 to 4, s_r from 1 to 5 %, N from 3200 to 12800, gain from 1e-3
  to 1e3.
- Added to every signal:
  - 5th and 7th harmonics, a 3rd harmonic, and a 2nd harmonic at −55 dB;
  - 0.5 % load amplitude fluctuation;
  - supply frequency wander;
  - −60 dB white noise;
  - healthy inherent sidebands at about −60 dB, and 2 % inherent current unbalance.

**Results** (40 to 60 cases per class):
- C = 3: about 95 % accuracy.
- C = 1: H, BRB and SE correct in about 97 % of cases. VU correctly falls back to Healthy.
- `check_rules.py` confirms that the forbidden tokens are absent, that the BRB block structure is correct, that a
  stubbed BRB block still runs, and that the network is scale invariant.

## 6. Known limits (physical, not tuning)
- **BRB at light load or in short windows** (2sf < 2/T, or below 1/3 load) is not detectable by design.
- **2-pole machines (P = 1):** f+f_r lies sf away from 2f, and f−f_r = sf lies near DC. Both can fall inside the masks,
  in which case SE is blind for those windows.
- **Frequency coincidence:** when 2s ≈ (1−s)/P (large slip, low f, many poles), the BRB and SE lines coincide and
  cannot be separated by frequency. The 0.8 cap gives such lines to SE.
- **Mechanical load oscillations** at exactly 2sf, for example from gearboxes, would look like BRB. Real eccentricity
  and unbalance levels vary by manufacturer, so the thresholds are physical class boundaries, not calibrated values.
