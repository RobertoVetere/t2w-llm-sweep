# REASONING iter2

## What I observed
- iter1 was accepted and classifies all 6 cases correctly (B logit 3.5 on #0, 2.5 on #1-#5).
- iter1 has a weakness it already named: it measures impulsiveness as the kurtosis of the whole 0.5 s window. One knock that has nothing to do with the bearing (looseness, a hit on the housing, an electrical spike) is enough to trigger it. I tested this by adding a single decaying 3.5 kHz burst to healthy window #4. iter1 called it **B** at burst amplitudes of 8, 10 and 20 times the signal standard deviation. That is a false alarm.
- I split each band-passed signal into stretches one cage revolution long (1/FTF, about 86 ms at 1750 rpm, 5 stretches per window) and measured excess kurtosis in each stretch:
  - Ball window #0: the impulsiveness comes back in most cage revolutions. In the 3-6 kHz band the excess kurtosis is 4.3, 2.1, 0.6, 3.1, 3.0, and the 1-3 kHz band behaves the same way. The median over stretches, taking the most impulsive band, is 2.84.
  - Healthy windows #1-#5: the median over stretches is at most 0.59 in every band.

## Physics behind the change
A ball defect travels with the cage. It enters the load zone once per cage revolution, and while it is loaded it strikes the races, irregularly, because the ball's spin axis wanders. So a real ball fault is impulsive in most cage revolutions, even though it does not make clean envelope lines. An isolated knock lands in only one revolution. "Impulsive in the majority of cage revolutions" is therefore a ball-consistent test that one-off knocks do not pass.

## What I changed (`iter2.py`)
- v1 (`HandNet`) is kept unchanged, and so are iter1's race-exclusion logic and logit shape (B_GAIN, RACE_MARGIN, RACE_PEN).
- **Impulsiveness statistic.** Old: kurtosis over the whole window. New, in three steps:
  1. Split each band into stretches of one cage revolution. The stretch length is `FS / (fault_orders()['ftf'] * rpm/60)`, so it follows geometry and speed.
  2. Compute excess kurtosis in each stretch and take the **median** over stretches. A single knock affects at most one stretch.
  3. Take the maximum over bands.
- At least 3 stretches are always used (`MIN_SUB = 3`), so the majority vote stays meaningful when the cage period is long (low rpm).
- **Thresholds:** K_EXC0 1.5 → 1.0 and K_RAMP 1.5 → 1.0, so the evidence saturates at excess 2.0.
  - A stretch is about 1/5 of the window. In the narrowest band, N_eff ≈ 2·B·T ≈ 340, so the estimator's standard deviation is about 0.27. Taking the median of 5 stretches reduces that by about 0.55×, giving about 0.15.
  - An excess of 1.0 is therefore more than 6 sigma above Gaussian noise. The median is a more conservative statistic than the whole-window value, which is why the threshold can be lower than iter1's.
  - Checked by inspection: healthy medians are ≤ 0.6.
- No fault frequency is hard-coded. The FTF used for the stretch length comes from `fault_orders()`, and v1 still takes all its lines from `templates()`.

## Expected results on these cases (verified by running the network)
| # | true | stat (median excess kurt) | logits N/IR/B/OR | predicted |
|---|---|---|---|---|
| 0 | B | 2.84 | 3.00 / 0.77 / 3.50 / 1.98 | B (correct) |
| 1-5 | Normal | 0.36-0.59 | 3.00 / ~0.1 / 2.50 / ~0.1 | Normal (correct) |

Expected balanced accuracy: 1.0, the same as iter1.

## Checks on classes not in the data (synthetic, added to healthy #4)
- **Single knock** at amplitudes 8, 10 and 20 times the signal standard deviation: iter1 → B (false alarm), iter2 → **Normal**.
- **Periodic impact trains at BPFI or BPFO** (amplitudes 3-16 times the signal standard deviation): iter1 and iter2 make identical decisions. IR is detected from amplitude 5 and OR from amplitude 4, with Normal below those amplitudes, exactly as in v1. Neither version ever calls B for these trains.

## Limitations
- If the ball defect stays out of contact for more than half the cage revolutions in a window, the median will miss it. In that case the stretches with impulses are the minority, and the whole-window kurtosis in iter1 might have caught it. This is the price of rejecting single knocks.
- At very low speed (cage period longer than WIN/3) each stretch is shorter than a cage revolution, and the majority argument gets weaker.
- v1 itself (`HandNet`) raises an error at high speed (e.g. 3600 rpm) because 3×BPFI falls outside FGRID (5-600 Hz). This is outside iter2's scope, but it should be fixed in the base before moving the network to faster machines.
