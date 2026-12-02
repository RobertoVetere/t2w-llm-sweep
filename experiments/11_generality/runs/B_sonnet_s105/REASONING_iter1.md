# REASONING iter1

## Observed
- The ball window (rpm 1730) has envelope-spectrum lines (bands 1-3 kHz and 3-6 kHz) at FTF (~11.5 Hz, z 4.5-4.7) and 3xFTF (~34 Hz, z 4.2), with 2xFTF weaker (z 1-2.5). A line near 65 Hz (2.25x shaft) is likely BSF shifted ~4% by ball slip, outside v1's 1% tolerance. At 2xBSF/4xBSF (v1's templates) z is only ~1 or less. So v1 looked in the wrong place for this window.
- Healthy windows: z at FTF, 2FTF, 3FTF is 0.0-0.6, so the cage lines separate the classes. The only healthy peaks are shaft harmonics and a 4x-shaft line, none near a fault line.

## Change
- Added a second ball-fault route: a cage (FTF) route with harmonics 1, 2, 3 weighted 1, 0.5, 1. This is a weighted mean of z-scores, the same construction as v1's templates. FTF comes from `fault_orders()`.
- Physical argument: a ball defect rides on the cage, so its impacts are modulated at FTF, and this is independent of BSF slip.
- Ball score = max(BSF route, cage route). IR and OR scores, the Normal constant (TAU=3) and all other v1 weights are unchanged, so IR/OR behaviour is the same as v1.
- The 0.5 weight on the 2nd harmonic was chosen by inspection of the single ball window. Equal weights would give a score of about 3.2 in the best band, which is marginal.

## Expected on these cases
- Ball window: B logit 3.67 against Normal 3.0, so it should be classified B (margin is small).
- 5 healthy windows: B logit 0.16-0.28, so Normal. Expected 6/6.
- IR/OR: logits identical to v1 by construction.

## Caveats
- One ball example only. The margin is thin (3.67 vs 3.0).
- Ball slip shifts the BSF lines, so a wider BSF tolerance could be considered later; I did not change it because there is no second example.
