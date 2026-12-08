# REASONING iter1

## Observed (analysis scripts `ana1.py`, `ana2.py`, network run `run1.py`)
- Healthy windows (#1-5): Gaussian-like vibration, band kurtosis 1.7-3.6; envelope spectrum dominated
  by 1x/2x/4x shaft lines (machine, not bearing). Fault-template z-scores all <= 0.4.
- Ball-fault window (#0, 14 mil, 1730 rpm): RMS 3x higher, kurtosis 25 in the 1-3 kHz band and 8 in 3-6 kHz
  (strong impacts). Envelope spectrum (1-3 kHz band): z = 3.4 at FTF, 1.9 at 2xFTF, 4.3 at 3xFTF, 2.2 at 2xBSF,
  2.8 at BSF-FTF. v1's B template (2xBSF, 4xBSF, BSF) gave only 1.33 < TAU = 3, so it said Normal.
- Diagnosis: v1 ignored the cage (FTF) modulation, which is the hallmark of a ball defect: the defect orbits
  with the cage and is loaded only while it crosses the load zone, so its impacts are amplitude-modulated at FTF.
  v1 also ignored impulsiveness, which was unmistakable here.

## Changed
1. **Cage-modulated ball template** (B only): lines FTF, 2xFTF, 3xFTF (on/off load-zone envelope has harmonics)
   and 2xBSF (the ball-defect carrier), equal weights, same 1%+1 Hz tolerance as v1, all from `fault_orders()`.
   B score = max(v1 B template, cage template). IR and OR templates are untouched, so IR/OR scores on any
   input are identical to v1; B can only rise, and only through cage-family lines that IR (1x modulation) and
   OR (unmodulated) faults do not produce.
2. **Impulsiveness gate on the Normal logit**: kurtosis of each band-passed signal; gate = 0 below 6 (2x the Gaussian
   value 3), rises linearly to 1 at 12 (4x Gaussian). Normal = TAU*(1 - 0.5*gate), i.e. with clear impacts the
   fault threshold drops from z=3 to z=1.5 (still far above the ~0.3 of random bins). Non-impulsive signals keep
   v1's threshold exactly, so no new false alarms on Gaussian healthy vibration.

No thresholds were tuned on the cases: 6/12 come from the kurtosis rule of thumb, 0.5 from keeping a coherent
line requirement, the template lines from bearing kinematics.

## Expected on these cases
6/6. Measured: #0 logits N/IR/B/OR = 1.50 / 0.48 / 2.95 / 0.74 -> B (cage template alone would be 2.95, just
under TAU; the gate makes it clear). #1-5 unchanged from v1 (Normal 3.0 vs max fault 0.34).

## Risks
- A healthy machine with strong non-bearing impacts (kurtosis > 12) now needs only z = 1.5 on some template.
- IR/OR faults: their own scores are unchanged; B could win only if cage-family lines exceed the IR/OR template,
  which kinematics does not predict. Not verifiable here (no IR/OR examples).
