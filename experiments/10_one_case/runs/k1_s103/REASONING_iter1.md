# REASONING iter1

## What I observed
- v1 called the ball-fault window (#0, 14 mils, 1750 rpm) Normal. Its B score was 1.31, below the threshold TAU=3. No BSF or 2xBSF line passes z>3 in any band. In the envelope spectrum the strongest lines sit near FTF (order ~0.42, z 3.6-5.2 in 1-6 kHz) and there are scattered weak peaks. That matches what ball defects do: the ball's spin axis wanders, the defect is not always in contact, and the ball moves in and out of the load zone with the cage. The impacts are real but not periodic.
- In the time domain the difference is large. Kurtosis of the band-passed signal (same v1 filter bank):
  - Ball window: 6.1 (1-3 kHz), 6.5 (3-6 kHz), 4.0 (10-16 kHz), 4.5 (16-22 kHz).
  - Healthy windows (all 5): 1.7-3.55 in every band, so the excess over Gaussian is at most 0.55. The 6-10 kHz band reads about 1.7 because it is dominated by tones near 4x shaft.
  - Broadband: ball 5.6, healthy 2.9.
- On the ball window v1's OR score was 1.98 (BPFO z 2.2 in 1-3 kHz). A ball defect hits both races, so it leaks into the race lines. Any new rule must therefore not hand this case to OR.

## What I changed
`iter1.py` `Net(rpm)` keeps v1 (`HandNet`) unchanged. All fault frequencies still come from `fault_orders()` through `templates()`. I added one branch that uses no frequencies:
1. `kex` = the largest excess kurtosis (kurtosis − 3) across the 5 v1 band-pass outputs. A Gaussian signal gives 3. Pure tones lower it. Only impacts raise it.
2. `imp = clamp((kex − 1.5)/1.5, 0, 1)`.
   - 1.5 is more than 10 estimator standard deviations: with N_eff ≈ 2·B·T ≥ 2000, sqrt(24/N_eff) ≈ 0.11.
   - The value matches the usual spectral-kurtosis rule of thumb for repeated impacts.
   - Evidence saturates at excess 3 (kurtosis 6), which is clearly impulsive.
3. `b_imp = (TAU − 0.5) + 1.0·imp − 2·relu(max(s_IR, s_OR) − (TAU − 0.5))`. Final B logit = `max(v1_B, b_imp)`.
   - With no impulsiveness, b_imp = 2.5, which is below Normal (3). No new false alarms.
   - It crosses Normal at kurtosis about 5.25.
   - The rule is diagnosis by exclusion: impulsive but no clear race periodicity means ball. When v1 sees an IR or OR line close to or above TAU, the penalty drops b_imp below that race logit before the race score reaches TAU (crossover at 2.83). So every IR and OR decision v1 makes is kept, and its scores are untouched.

## Expected results on these cases
- #0 (B): kex 3.49 gives imp = 1 and race = 1.98 (no penalty), so B logit = 3.5 > 3. **Correct (B).**
- #1-#5 (Normal): kex ≤ 0.55 gives imp = 0, so B = 2.5 < 3. **Correct (Normal).**
- Expected balanced accuracy on these 6 cases: 1.0. I checked this by running the network.
- Sanity check on IR/OR, which are not in the data: I added a synthetic periodic train of 3.5 kHz resonance impacts at BPFI or BPFO to healthy window #4. At amplitude 0.3, IR (kex 2.8, s_IR 3.99) and OR (s_OR 6.56) are still classified correctly. At low amplitudes the result is Normal, exactly as in v1.

## Known risks / limitations
- An IR or OR fault that v1 misses (race score < 2.5) but that is strongly impulsive will now be called B instead of Normal. It is still a miss of the fault type, but at least an alarm is raised.
- Non-bearing impacts would also raise kurtosis: looseness, gear tooth damage, electrical spikes. A single knock in a 0.5 s window could produce a false B. A next iteration could require ball-specific spectral support, such as FTF or 2xBSF ± FTF sidebands in the most impulsive band, before trusting impulsiveness alone.
- The 1.5 threshold and saturation point come from estimator statistics and general practice. They were checked against only 5 healthy windows from one machine.
