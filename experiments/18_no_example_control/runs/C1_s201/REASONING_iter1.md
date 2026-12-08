# REASONING iter1

## What I observed
- v1 missed the 21-mil ball fault (window 0) and called it Normal: logits N 3.00 / IR 1.39 / B 0.86 / OR 2.76.
  Its envelope spectrum has no clean BSF or 2xBSF line (z at BSF 0.4-0.6, at 2xBSF 0.3-1.2). The strongest
  peaks are at about 2x shaft and scattered orders (2.67, 7.2, 10.8). OR evidence (2.76) comes close to TAU without
  passing it. That is a coincidence, not a real outer-race signature.
- The ball window is still very different from healthy. RMS is 0.18 against 0.064, and the 1-3 kHz power is about 40x
  higher. The 3-6 kHz band is clearly non-Gaussian: band-passed kurtosis 5.53, against 2.7-3.15 in the 5 healthy windows.
  Gaussian vibration gives 3. Healthy bands that hold real energy are Gaussian (1-3 kHz, 3-6 kHz: about 3) or
  sub-Gaussian/tonal (6-10 kHz: 1.7).
- v1 cannot see any of this. The LayerNorm z-scores the envelope spectrum, which removes level, and v1 only scores
  periodic lines at kinematic orders.

## Physics behind the change
A ball defect is the textbook case of a weak or smeared envelope signature. The ball spins about a wandering axis. The
defect strikes a race only when it faces it, and it enters and leaves the load zone at cage rate. Balls also slip.
So the impacts are not phase-locked to BSF, although they still produce bursts in the structural resonances. The
kurtosis of a band-passed signal (spectral kurtosis) measures those bursts. It is scale-invariant, so it does not depend
on sensor gain, speed or machine. A race defect is fixed in the inner or outer ring, so it gives both high kurtosis
and clear lines at BPFI or BPFO.

## What I changed (`iter1.py`, class `Net`)
- v1 is kept untouched inside (`self.v1 = HandNet(rpm)`). All fault frequencies still come from `fault_orders()`
  through `templates()`.
- I added a spectral-kurtosis path on v1's own filter bank: `kurt_k = E|y_k|^4 / (E|y_k|^2)^2`.
  - Bands with less than 1% (-20 dB) of the strongest band's power are ignored, because their kurtosis reflects the
    electronics noise floor and not mechanics.
  - Threshold: excess kurtosis 1.0. The estimate's sampling std is sqrt(24/N) with N = 2BT >= 2000, so 1.0 is about 9 sigma.
  - The soft step has half-width 0.5.
- New B logit = max(v1 B score, b_anom), where b_anom = TAU + clamp(kex_max - 1, -0.5, 0.5) - 1e3 * relu(max(sIR, sOR) - TAU).
  - So "impulsive but not periodic" is declared B.
  - If v1 already found an IR or OR periodic signature (score > TAU), the gate mutes the new path, so v1's IR/OR
    decisions are preserved.
  - With no impulsiveness, b_anom = TAU - 0.5, below Normal's TAU. A window that v1 called Normal stays Normal unless
    some energetic band is clearly non-Gaussian.

## Expected results on these cases
I ran it on all 6: **6/6 correct**.
- Window 0 (B): B logit 3.5 against Normal 3.0. Excess kurtosis in the 3-6 kHz band is 2.53.
- Windows 1-5 (Normal): B logit 2.5. Their largest excess kurtosis among energetic bands is at most 0.35, 0.65 below
  the threshold.

## Risks and what was not tested
- IR or OR faults that v1 missed (score < TAU) but that are impulsive will now be called B instead of Normal. That is
  still wrong, but it is a detection instead of a silent miss. IR/OR faults that v1 caught are unchanged.
- The ball case is only one window. Margins: kex 2.53 against threshold 1.0, and v1's OR score 2.76 against TAU = 3.
  If a ball window's OR score happened to cross TAU, v1's OR decision would win.
- Healthy machines with genuinely impulsive but harmless sources (looseness, gear tooth impacts, electrical spikes in an
  energetic band) could raise false B alarms. The -20 dB floor rule only guards against the low-energy bands.
