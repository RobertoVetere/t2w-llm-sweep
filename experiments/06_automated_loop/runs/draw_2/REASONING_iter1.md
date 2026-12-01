# REASONING — iter1

## What I observed (analysis scripts kept outside the run directory)

1. **Normal is never impulsive.** Excess kurtosis of every band-passed signal is at most 0.6 in the 5 Normal
   windows (the 6–10 kHz band is −1.3, which means a pure tone). In every fault window the largest band kurtosis is
   ≥ 5.1 (IR 6.5–26.6, B 9.2–227, OR 9.5–39.5). v1 ignored this and kept a fixed Normal logit of 3, so any fault
   whose line z-score fell below 3 was called Normal. That caused both IR misses (#8, #9) and 4 B misses.
2. **v1 diluted real race detections.** The BPFI line is clear in all IR windows (z 3.7–9.9). But v1 averaged it
   with 3×BPFI and the sidebands, so #8 scored only 2.0. In #8 the ±1× shaft sidebands around BPFI are strong
   (z 3.4 / 2.2). That is the expected inner-race signature, because the inner race carries the defect through
   the load zone once per revolution.
3. **Ball faults show weak, slipped lines.** In the B windows the race lines are weak (BPFO ≤ 3.5, BPFI ≤ 1.1,
   except #13). The ball-specific evidence:
   - **FTF:** load-zone modulation at cage speed. z 4.9 / 2.5 / 5.0 in #10, #11, #12.
   - **2×BSF:** the defect strikes both races once per spin revolution. In #10 and #14 it sits about 3.5 % below
     the kinematic value (4.55× instead of 4.71×), which is consistent with slip.

   v1's tolerance (±1 % + 1 Hz) missed this.
4. **The BSF fundamental (2.36×) is contaminated in IR windows** (z ≈ 4.5) by the BPFI − 3× sideband family.
   I dropped it.
5. **#13 (B, 21 mil) looks like an inner-race fault:** BPFI z 4.3 and 2×BPFI z 3.4, with almost no ball evidence.
   I did not find a physical feature that separates it, and I did not force one.
6. The strong line at about 3.93–4.00× in the Normal windows does not belong to any fault frequency. It falls
   outside every window the network uses.

## What I changed (`iter1.py`, class `Net(rpm)`)

The front end is the same as v1: band-pass bank → |·| → envelope → Fourier magnitude → per-band z-score.
All frequencies come from `fault_orders()`. The changes:

- **Kurtosis gate `g`.** I compute the excess kurtosis of each band-passed signal (the ReLU pair difference gives
  back y). `g = clip((Kmax − 1)/(3 − 1), 0, 1)`.
  - Lower threshold 1: Gaussian noise gives 0 ± 0.11 (N_eff ≈ 2·W·T ≥ 2000), and tones give negative values,
    so 1 can only come from transients.
  - Upper threshold 3: the textbook "clearly impulsive" level.
  - Kurtosis is scale-free, so it carries over to other machines.
- **Normal logit = TAU·(1 − g).** Once impacts are proven, the healthy prior is withdrawn. When the signal is not
  impulsive, the logic is exactly v1's (a race line must exceed TAU = 3).
- **IR score** = z(BPFI) + 0.5·max(z(BPFI − 1×), z(BPFI + 1×)). This is the carrier plus the shaft-modulation
  sideband. The sideband gets half weight because it is a secondary effect of the same impacts.
- **OR score** = z(BPFO), the fundamental only. It is the strongest line of a periodic impact train, and the outer
  race is stationary, so there is no modulation.
- **B score** = max(z(2×BSF), z(FTF)) + 1.5·g.
  - **Tolerance:** −4 % / +1 % (+1 Hz). It is one-sided because slip can only slow the balls and the cage.
  - **The 1.5·g term** is a diagnosis-by-elimination prior. A ball defect rolls in and out of the contact track,
    so its lines are smeared. Impulsiveness is blamed on a race only if that race's line beats the ball evidence
    by about 1.5 σ.
  - **β = 1.5 is the only threshold chosen with the cases in view.** The cases allow β between 1.0 and 2.7:
    #11 needs β > 1.0, and #8 needs β < 2.7 once the IR sidebands are counted. 1.5 sits in that range and matches
    the usual "dominant peak" margin in a z-spectrum, where the maxima of the null distribution are about 1–2 σ.
- Removed 3×BPFI, 2×BPFO, BSF and 4×BSF from the scoring. They are weak in these data, or they overlap other
  families (2×BPFI ≈ 3×BPFO).

## Expected result on the 20 cases (checked by running the network)

**19 / 20, balanced accuracy 0.95.** All the Normal, IR and OR windows and B windows #10, #11, #12 and #14 are right.
**#13 (B) will be called IR.**

The tightest margins:
- #11: B 3.97 vs OR 3.47.
- #15: OR 4.90 vs B 3.79.
- #8: IR 5.42 vs B 4.18.

### Risks when transferring to other machines

- Any non-bearing impulsiveness, such as electrical spikes, looseness or gear impacts, will now default to "B".
  v1 would have stayed Normal.
- β and the slip tolerance are the parameters most likely to need review.
