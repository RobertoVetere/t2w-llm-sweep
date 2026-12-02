# REASONING iter1

## What I observed
- Ball-fault window (21 mils, 1730 rpm): RMS is 0.24, about 4x the healthy windows (0.063-0.066). Raw kurtosis is 25 (healthy windows are about 3).
  The kurtosis in each of v1's bands is 32.5 / 8.1 / 2.3 / 4.2 / 4.6. In the healthy windows the band kurtosis is between 1.7 and 3.64.
- The envelope spectrum of the ball window has **no clean BSF (68 Hz) or 2xBSF (136 Hz) line**. Its strongest peaks are BPFI (156 Hz, z=5 in 1-3 kHz), ~10.8x shaft, 1x shaft, and several weak peaks near BPFO.
  Because the impact energy is spread over many bins, v1's scores are all moderately high (IR 1.57, B 1.72, OR 2.83) but none crosses TAU=3. As a result v1 predicted Normal.
- Healthy windows have v1 race/ball scores below 0.6. Their envelope spectrum shows a strong ~4x-shaft line (114 Hz), which is not a fault frequency. v1 correctly ignores it.

## Physical interpretation
A race defect is struck at a strictly regular rate (BPFO/BPFI), which gives clean envelope lines. A ball defect is different:
- The ball's spin axis wanders in the cage pocket, so the defect does not hit the races on every spin.
- The cage (FTF) modulates the impacts as the ball moves through the load zone.

The result is strong but **irregular** impacts: very high impulsiveness with no clean 2xBSF comb. This matches what the window shows. Kurtosis measures impulsiveness and does not depend on periodicity, so it detects this signature.

## What changed (iter1.py)
- v1 (`HandNet`) is kept unchanged for the Normal, IR and OR logits. Fault frequencies still come only from `fault_orders()`/`templates()`.
- New ball path: I compute the kurtosis of each band with v1's own filter bank (`E[v^4]/E[v^2]^2`) and take the maximum over bands. A ramp maps it to I in [0,1].
  - The ramp starts at K0 = 6 (2x the Gaussian value; the estimator std is about 0.11 for N_eff ≥ 2000).
  - It reaches 1 at K1 = 9 (impact train with duty cycle ≤ ~1/9).
- `B = max(v1_B, I*(TAU+0.5) - 2*relu(max(IR,OR) - TAU))`.
  - An unexplained impulsive window beats Normal by 0.5.
  - A periodic race line takes precedence. With KAPPA = 2, IR/OR wins whenever its score exceeds TAU + 1/6. A specific periodic explanation beats the generic "aperiodic impacts" one.
- No thresholds were taken from case statistics. K0/K1 come from Gaussian/impact-train kurtosis values, and M/KAPPA come from the priority argument.

## Expected result on these cases
All 6 are correct (verified by running the net):
- Ball window: logits N/IR/B/OR = 3.00 / 1.57 / **3.50** / 2.83, predicted B.
- 5 healthy windows: max band kurtosis 3.43-3.64, which is far below K0=6. I=0, so they stay Normal with logits identical to v1.
- Balanced accuracy is expected to be 1.0.

## Risks / notes for next iterations
- IR/OR windows with clear race lines (score > TAU+1/6) behave as in v1.
- IR/OR windows that v1 already missed (predicted Normal) but that are very impulsive will now be labelled B instead of Normal. They were wrong before and are still wrong, but B precision drops.
- A healthy machine with non-bearing transients (impacts from looseness, electrical spikes) could trigger B. A possible guard for later is to require the impulses to repeat (for example, energy at FTF/2xBSF sidebands in the envelope), but that is not supported by evidence in this single case.
