# REASONING iter1

## What I observed
- **Structural bug in v1:** the template stage only had a Ball template (`templates()` returns only "B"). The IR and OR logits were hard-wired to 0, and Normal was a constant TAU = 3. v1 could never report an inner-race or outer-race fault, whatever the signal. That is why it "never raised a false alarm" and also why it missed the IR fault.
- **IR window (14 mils, 1750 rpm), envelope spectrum z-scores (band 1-3 kHz / 3-6 kHz):**
  - BPFI (5.415x, 158 Hz): 4.1 / 3.2.
  - Lower shaft sidebands BPFI - k*fr are clearly present: 129 Hz (BPFI-1x) at 3.4, 100 Hz (BPFI-2x) at 3.7, 70 Hz (BPFI-3x) at 4.8.
  - 1x shaft is strong (6.0).
  - Kurtosis of the raw window is 21 (healthy windows: about 2.9).
  - 2xBPFI is weak (0.8).
  - This is the textbook pattern of an inner-race defect: the defect rotates with the shaft through the load zone, so the impact train at BPFI is amplitude-modulated at 1x.
- **BSF bin and the IR window:** the BSF bin (68.7 Hz) reads 4.8 in the IR window only because BPFI - 3*fr = 70.4 Hz falls inside its tolerance. This is a geometric coincidence. v1's Ball template weights the BSF fundamental at only 0.5 out of 2.5, so B stays at 1.11. I keep it that way.
- **Healthy windows:** they carry strong integer shaft harmonics in the 3-6 kHz band: 4x (116 Hz) at z up to 4.8, and 8x. That is above TAU, so any "largest peak anywhere" detector would raise false alarms. Fault templates must stay off integer shaft harmonics.

## What I changed
1. **IR template:**
   - Slots: BPFI; the stronger of the two sidebands BPFI ± 1x (one slot, max over both); 2xBPFI.
   - Combination: Stouffer's rule, sum(z)/sqrt(n). Each slot is a z-score that is approximately unit-variance noise on a healthy bearing, so the combined statistic is also unit-variance. That lets the same a-priori threshold TAU = 3 keep its false-alarm meaning while independent confirmations add up.
2. **OR template:**
   - Slots: BPFO and 2xBPFO (a stationary defect gives a harmonic series with no shaft modulation), combined with Stouffer.
   - 3xBPFO is excluded because 3·3.585 = 10.755 and 2·5.415 = 10.83 overlap within the bin tolerance. With it, an IR fault would vote for OR.
3. **Voronoi bin assignment for the IR/OR slots:**
   - A bin is kept only if its own line is the nearest physical line to it. Competing lines are every fault line and every integer shaft harmonic k·fr.
   - Integer shaft harmonics come from unbalance, misalignment or meshing, not from the bearing. Healthy machines show them.
   - The rule is computed from `fault_orders()` and rpm, so it adapts to a new geometry or speed. A slot that ends up empty (lines that cannot be told apart) is dropped.
4. **Unchanged from v1:**
   - The Ball template (same bins, same weighted mean), so B behaviour is preserved exactly.
   - Normal = TAU constant.
   - The tolerance (1% + 1 Hz).
   - The whole front end (filter bank, envelope, Fourier, LayerNorm).
5. All frequencies come from `t2w_base.fault_orders()`. No threshold was tuned on the cases: TAU is v1's a-priori 3-sigma, and the weights are equal or Stouffer-normalized.

## Results on these cases (run)
| # | true | logits N/IR/B/OR | pred |
|---|---|---|---|
| 0 | IR | 3.00 / 4.84 / 1.11 / 0.46 | IR |
| 1-5 | Normal | 3.00 / ≤0.35 / ≤0.20 / ≤0.25 | Normal |

- I expect all 6 cases to be right (balanced accuracy 1.0).
- The IR margin is 1.84 above TAU. The largest healthy fault score is 0.35, far below TAU.
- The B logits are identical to v1 on every window.

## Risks / not verified
- OR, and IR at other fault sizes, have no examples here, so the OR template is reasoned only.
- A very small IR fault whose sidebands and harmonic are pure noise would score about z_BPFI/sqrt(3). That is less sensitive than BPFI alone when the fundamental is the only evidence. I accept this as the price of the specificity that the strong healthy 4x and 8x lines demand.
