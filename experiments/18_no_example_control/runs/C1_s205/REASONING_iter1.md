# REASONING iter1

## What I observed (analysis scripts: an1.py, an2.py, an3.py, run1.py)
- The missed ball-fault window (#0, 7 mils, 1730 rpm) has **no usable envelope line**. With finer
  envelope spectra (several demodulation bands, 0.125 Hz zero-padding) the BSF family stays at z of about 1.5-2.7.
  The strongest line near 3xBSF (7.07x) is actually at 7.162x, which is **2xBPFO** (7.170x), not a
  ball line. Lowering the B template threshold would therefore produce a false alarm, or label an
  OR line as B. The envelope looks like Gaussian noise (envelope std/mean 0.55, Rayleigh value
  0.52; signal kurtosis 3.1).
- The **power spectrum** is what changed. About 80 % of the window's power sits in one resonance at
  2.5-3.5 kHz, 45x the healthy level there. In the healthy windows the power is spread out: about 16 % at 300-500 Hz,
  23 % at 4-5 kHz, 22 % at 8-10 kHz and the rest elsewhere. The largest share in any single octave band
  is about 0.29-0.33.
- That resonance sits on the v1 band edge at 3 kHz, so v1's 1-3 kHz and 3-6 kHz filters each saw only part of it.

## What I changed
v1 (`HandNet`) is kept unchanged as the envelope-line detector. I added one path for the ball fault:
1. **Energy filter bank.** It uses the v1 bands plus 4 bands that straddle each v1 edge, running from the
   geometric centre of one band to the geometric centre of the next. The filters are the same windowed-sinc
   design, scaled to unit gain, so that band power / total power is the fraction of the window's power in that band.
2. **Resonance score** `r = TAU * frac / 0.5`, where `frac` is the largest single-band fraction. `r`
   equals the Normal logit (TAU) when one band holds half of all vibration power. Physical argument:
   a defect that is not phase-locked drives one structural resonance until it dominates every other
   source in the machine. A ball defect behaves this way: it hits both races, its spin axis wanders and it
   moves through the load zone with the cage. Its envelope lines are weak and smeared, but the
   resonance is still driven.
3. **Protection of IR/OR.** `r` is capped at `TAU + 1`, so a race fault with lines above z = 4
   always beats it. `r` is also reduced by `BETA * relu(max(IR, OR) - TAU)` with `BETA = TAU/(CAP-TAU)`.
   When a race line is detected, the race fault explains the excited resonance, so it is not
   credited to the ball.
4. B logit = max(v1 B line score, r). The Normal, IR and OR logits are exactly v1's.
All fault frequencies still come from `fault_orders()` through v1's templates. Nothing in the new path depends on
rpm or geometry. It depends only on the band layout and two round physical constants (half the power, cap of one z-unit).

## Expected result on these cases
| # | true | frac | logits N/IR/B/OR | predicted |
|---|---|---|---|---|
| 0 | B | 0.84 | 3.00 / 0.67 / 4.00 / 1.12 | B |
| 1-5 | Normal | 0.29-0.33 | 3.00 / ~0.1 / 1.7-2.0 / ~0.3 | Normal |
6/6 correct, balanced accuracy 1.0. The healthy windows keep a margin of about 1 logit unit (frac ≤ 0.33 against 0.5).

Synthetic sanity checks (not used to set anything):
- white noise: frac 0.25, predicted Normal
- 1x shaft tone: frac 0, predicted Normal
- impulses at BPFO ringing at 3 kHz: predicted OR, 8.2
- impulses at BPFI ringing at 3 kHz with 1x modulation: predicted IR, 5.05 (frac 0.48, inhibited anyway)

## Risks / what is not validated
- Any **non-bearing source that puts more than half the power in one kHz band** will be called B. Examples are a
  strong gear-mesh tone, or a resonance excited by flow or cavitation. On a new machine this is the main false-alarm risk.
  A tonality check could be added, since a mesh tone is a line and a driven resonance is a broad hump.
- A weak race fault (line score between 3 and 4) with a dominant resonance is partly protected by the
  inhibition. It still depends on the line score exceeding TAU.
- One fault window is evidence of one bearing at one size and speed. Ball faults that do not dominate
  the spectrum (frac < 0.5) are still missed.
